"""
A command-line feature-matching tool built on top of the XFeat + LightGlue
models (Zhu et al., verlab/accelerated_features), used here as the image
registration step for a satellite-image-to-3D-reconstruction pipeline:
matching keypoints across overlapping satellite image pairs is what allows
consecutive frames to be aligned before terrain reconstruction.

Unlike a single-pair demo, this script:
  - accepts arbitrary local image pairs (not just the library's sample images)
  - batch-processes a whole folder of sequential image pairs
  - saves the estimated homography and inlier ratio for each pair to disk,
    for use as input to a downstream reconstruction step
  - exposes tunable parameters (top_k keypoints, RANSAC threshold) via CLI

Usage:
    # Single pair
    python match_images.py --image1 ref.png --image2 tgt.png --output-dir out/

    # Batch: matches consecutive images in a folder (frame_001.jpg <-> frame_002.jpg, ...)
    python match_images.py --folder satellite_frames/ --output-dir out/
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch


def load_xfeat(top_k: int = 4096):
    return torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=top_k)


def match_pair(xfeat, img1: np.ndarray, img2: np.ndarray, top_k: int, ransac_thresh: float):
    out0 = xfeat.detectAndCompute(img1, top_k=top_k)[0]
    out1 = xfeat.detectAndCompute(img2, top_k=top_k)[0]
    out0.update({"image_size": (img1.shape[1], img1.shape[0])})
    out1.update({"image_size": (img2.shape[1], img2.shape[0])})

    mkpts_0, mkpts_1 = xfeat.match_lighterglue(out0, out1)

    H, mask = cv2.findHomography(
        mkpts_0, mkpts_1, cv2.USAC_MAGSAC, ransac_thresh, maxIters=1_000, confidence=0.999
    )
    inlier_ratio = float(np.sum(mask) / len(mask)) if mask is not None and len(mask) else 0.0

    return {
        "homography": H.tolist() if H is not None else None,
        "inlier_ratio": inlier_ratio,
        "num_matches": int(len(mkpts_0)),
    }


def draw_matches(img1, img2, mkpts_0, mkpts_1, mask):
    keypoints1 = [cv2.KeyPoint(float(p[0]), float(p[1]), 5) for p in mkpts_0]
    keypoints2 = [cv2.KeyPoint(float(p[0]), float(p[1]), 5) for p in mkpts_1]
    matches = [cv2.DMatch(i, i, 0) for i in range(len(mask)) if mask[i]]
    return cv2.drawMatches(
        img1, keypoints1, img2, keypoints2, matches, None, matchColor=(0, 255, 0), flags=2
    )


def process_pair(xfeat, path1: str, path2: str, output_dir: str, top_k: int, ransac_thresh: float):
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)
    if img1 is None or img2 is None:
        print(f"Skipping pair ({path1}, {path2}): could not read one or both images")
        return

    result = match_pair(xfeat, img1, img2, top_k, ransac_thresh)

    pair_name = f"{Path(path1).stem}__{Path(path2).stem}"
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{pair_name}.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"{pair_name}: {result['num_matches']} matches, inlier ratio {result['inlier_ratio']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image1", help="Path to the first image")
    parser.add_argument("--image2", help="Path to the second image")
    parser.add_argument("--folder", help="Folder of sequential images to match consecutively")
    parser.add_argument("--output-dir", default="matches_out")
    parser.add_argument("--top-k", type=int, default=4096)
    parser.add_argument("--ransac-thresh", type=float, default=3.5)
    args = parser.parse_args()

    xfeat = load_xfeat(args.top_k)

    if args.folder:
        images = sorted(
            [str(p) for p in Path(args.folder).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
        )
        for path1, path2 in zip(images, images[1:]):
            process_pair(xfeat, path1, path2, args.output_dir, args.top_k, args.ransac_thresh)
    elif args.image1 and args.image2:
        process_pair(xfeat, args.image1, args.image2, args.output_dir, args.top_k, args.ransac_thresh)
    else:
        parser.error("Provide either --folder, or both --image1 and --image2")


if __name__ == "__main__":
    main()
