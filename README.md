# Satellite Image Feature Matching (XFeat + LightGlue)

A batch feature-matching CLI used as the image-registration step for a
satellite-image-to-3D-reconstruction pipeline: before terrain can be
reconstructed from a sequence of satellite frames, overlapping frames need
to be matched and aligned. This tool matches keypoints between image pairs
using XFeat + LightGlue, estimates the homography between them, and saves
the results for a downstream reconstruction stage.

## What it does
- Loads the pretrained XFeat feature extractor and LightGlue matcher via
  `torch.hub`.
- Matches a single image pair, **or** batch-matches every consecutive pair
  in a folder of sequential frames.
- Estimates a robust homography (MAGSAC) between each pair and reports the
  inlier ratio and match count.
- Saves per-pair results (homography matrix, inlier ratio, match count) as
  JSON, ready to feed into a reconstruction/stitching pipeline.

## Tech stack
Python, PyTorch, OpenCV, Kornia

## Usage
```bash
pip install -r requirements.txt

# Single pair
python match_images.py --image1 ref.png --image2 tgt.png --output-dir out/

# Batch: matches consecutive frames in a folder
python match_images.py --folder satellite_frames/ --output-dir out/
```

## Acknowledgements
Built on top of **XFeat** and **LightGlue** from the
[verlab/accelerated_features](https://github.com/verlab/accelerated_features)
repository (Potje et al.). The pretrained model and core matching call are
theirs, loaded via `torch.hub`; this repo adds the batch-processing CLI,
homography export, and folder-based sequential-matching workflow used for
the satellite reconstruction use case.
