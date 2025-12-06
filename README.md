# Content-Adaptive Watermarking for Generative Video

This repository implements a content-adaptive frequency-domain video watermarking system with an adversarially trained detector. The pipeline embeds robust DCT-based watermarks per frame, performs temporal detection using a GRU model, and evaluates resilience against real-world distortions and generative model transformations.

## Features

### Watermark Embedding

* DCT-based per-frame embedding
* Keyed pseudo-random coefficient selection
* Content-adaptive embedding strength
* Error-correcting code (Hamming 7,4)

### Watermark Detection

* Lightweight CNN-based detector
* GRU-based temporal decision model
* Bit recovery using ECC
* Robustness against common and adversarial distortions

### Attack Simulation

Robustness is evaluated under:

* Cropping
* JPEG-like compression
* Frame-rate changes
* Gaussian blur and Gaussian noise
* Random frame dropping
* Re-encoding
* Differentiable adversarial attacks

### Dataset Support

* Synthetic video generator (default)
* Local MP4 directory loader
* Optional Kinetics-subset downloader

## Project Structure

```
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
```

## Dataset Notes (Important)

This repository originally included large MP4 files (Kinetics subset), which were removed to comply with GitHub’s 100 MB file size limit.

### Synthetic Dataset

The synthetic dataset is used by default and does not require any download.
