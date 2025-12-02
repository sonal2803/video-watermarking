Content-Adaptive Watermarking for Generative Video

Overview
- Frequency-domain watermarking per-frame with keyed pseudo-random sequences
- Robustness evaluation under common edits: crop, JPEG-like compression, frame-rate changes
- Simple synthetic video generator for smoke testing

Quickstart (Conda)
1. Install Anaconda/Miniconda (already done).
2. From the project root, create the environment:
   - conda env create -f environment.yml
   - conda activate watermarking
3. Run the smoke test:
   - python tests/smoke_test.py

Project Layout
- `watermarking/`: Embed/extract utilities (DCT-based)
- `video_ops/`: Video I/O and synthetic generators
- `attacks/`: Basic distortion operators
- `datasets/`: Local video folder loader and Kinetics subset loader
- `scripts/`: Helpers like small Kinetics subset downloader
- `tests/`: Smoke tests and examples

Notes
- OpenCV is used for video I/O. On Windows, conda handles the binary build.
- The smoke test generates a synthetic video in-memory; no dataset needed.

Novelty Direction
- Adversarially train a lightweight detector against differentiable spatial, temporal, and compression edits.
- Evaluate cross-generator robustness and edge latency constraints.

Training (Prototype)
- Create/activate env, then run:
  - pip install -e .
  - python training/adv_train.py

Evaluation (Prototype)
- Baseline DCT detector TPR/FPR under attacks:
  - python evaluation/eval.py

Datasets
- Synthetic: used by default; no download needed.
- Local videos: point to a directory of MP4s with the `LocalVideoFolder` dataset.
- Kinetics small subset (demo):
  - python scripts/download_kinetics_subset.py
  - Manifest at `data/kinetics_subset/manifest.json` can be used with `KineticsSubset`.


