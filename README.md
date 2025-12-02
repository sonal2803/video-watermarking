# 🎥 Content-Adaptive Watermarking for Generative Video

This repository implements a content-adaptive frequency-domain video watermarking system with an adversarially trained detector. The pipeline embeds robust DCT-based watermarks per frame, performs temporal detection using GRU, and tests resilience against real-world distortions and generative model transformations.

---

## 🚀 Features

### Watermark Embedding
- DCT-based embedding per frame  
- Keyed pseudo-random coefficient selection  
- Content-adaptive embedding strength  
- Error-correcting code (Hamming 7,4)

### Watermark Detection
- Lightweight CNN detector  
- GRU temporal decision model  
- Bit recovery using ECC  
- Robust to common and adversarial distortions

### Attack Simulation
Robustness evaluated under:
- Cropping  
- JPEG-like compression  
- Frame-rate changes  
- Gaussian blur & noise  
- Random frame dropping  
- Re-encoding  
- Differentiable adversarial attacks

### Dataset Support
- Synthetic video generator (default)
- Local MP4 folder loader
- Optional Kinetics subset downloader

---

## 📁 Project Layout

watermarking/
embed.py
detect.py
ecc.py
video_ops/
io.py
synthetic.py
attacks/
compression.py
crop.py
augment.py
datasets/
local.py
kinetics.py
scripts/
download_kinetics_subset.py
tests/
smoke_test.py
training/
adv_train.py
evaluation/
eval.py

## 📂 Dataset Information (IMPORTANT)

This repository originally contained large MP4 files (Kinetics subset), but they were removed due to GitHub’s 100MB limit.

### Synthetic Dataset
Used by default — no download needed.
