# Model Inversion Attacks on CNNs for Face Recognition

Evaluating pixel-space and GAN-based model inversion attacks against a CNN face classifier, and benchmarking ten defense strategies against them — on the AT&T ORL face dataset.

**ENSIA** ·  2025/2026

## Team

Djabrir Houaria · Bouaziz Zineb · Kechoud Nada 
## Overview

Face recognition models are often assumed "safe" once the raw training images are discarded. This project shows that assumption doesn't hold: we reconstruct training identities directly from a trained model's weights using two attacks — a pixel-space optimization attack and a GAN-based latent inversion attack — then test ten candidate defenses against them.

**Bottom line:** both attacks hit 100% success against an undefended model. No single defense stops both — only combining Confidence Masking with Differentially Private SGD gets both attacks down to near zero.

## Key Results

| Attack | Success Rate | Reconstruction Quality (PSNR) |
|---|---|---|
| Pixel Inversion | 100% | ~14.4 dB |
| GAN Inversion | 100% | ~20.2 dB |

| Best Defenses | Pixel ASR | GAN ASR |
|---|---|---|
| Confidence Masking (alone) | 2.5% | 100% |
| DP-SGD, ε=8 (alone) | 100% | 40% |
| **Confidence Masking + DP-SGD** | **2.5%** | **0%** |

Standard regularization (data augmentation, adversarial training, smaller bottlenecks) gave no measurable protection against either attack. Full metrics, ablations, and reconstruction galleries are in the report.

## Repository Structure

```
.
├── data/               # AT&T ORL face dataset
├── notebooks/          # Experiment notebooks
├── src/                # Models, attacks, and defenses
├── requirements.txt
└── setup_project.py    # Project setup script
```

## Getting Started

```bash
git clone https://github.com/houria617/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
python setup_project.py
```

## Dataset

[AT&T ORL Database of Faces](https://www.kaggle.com/datasets/kasikrit/att-database-of-faces) — 400 grayscale images, 40 subjects, resized to 64×64. Split 6 train / 4 test images per subject.

## Reference

Full methodology, defense-by-defense analysis, and practical recommendations: see the project report.
