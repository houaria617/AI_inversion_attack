#!/usr/bin/env python3
"""
Setup script for Model Inversion Attack Project
Creates all missing files and fixes structure
"""
import os
import json

BASE_DIR = "project"
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")
SRC_DIR = os.path.join(BASE_DIR, "src")
MODELS_DIR = os.path.join(SRC_DIR, "models")
ATTACKS_DIR = os.path.join(SRC_DIR, "attacks")
UTILS_DIR = os.path.join(SRC_DIR, "utils")

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    print(f"✓ Directory: {path}")

def write_file(path, content):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✓ File: {path}")

def create_init_files():
    """Create all __init__.py files"""
    for d in [SRC_DIR, MODELS_DIR, ATTACKS_DIR, UTILS_DIR]:
        init_file = os.path.join(d, "__init__.py")
        write_file(init_file, "# Auto-generated\n")

# ============ SRC/MODELS/CLASSIFIER.PY ============
CLASSIFIER_PY = '''"""
SimpleCNN face classifier — identical to the one trained in notebook 01.
Kept here so all other modules can import it cleanly.
"""

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    Architecture:
        Conv(32) → ReLU → MaxPool
        Conv(64) → ReLU → MaxPool
        Conv(128) → ReLU → MaxPool
        Flatten → Linear(512) → ReLU → Linear(num_classes)

    Intentionally has NO dropout, NO batch norm — designed to overfit.
    This makes it highly vulnerable to model inversion attacks.
    """

    def __init__(self, num_classes: int = 40):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)


def load_classifier(path: str, num_classes: int = 40,
                    device: str = "cpu") -> SimpleCNN:
    """Load a trained classifier from a .pth file."""
    model = SimpleCNN(num_classes=num_classes)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    # Freeze all weights — attack only modifies the INPUT
    for p in model.parameters():
        p.requires_grad = False
    return model
'''

# ============ SRC/ATTACKS/PIXEL_INVERSION.PY ============
PIXEL_INV_PY = '''"""
Pixel-level Model Inversion Attack
===================================
Classic gradient-ascent attack operating directly in pixel space.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim


@dataclass
class PixelInversionConfig:
    """All hyper-parameters for the pixel-level attack."""
    num_steps: int   = 2000
    lr: float        = 0.05
    restarts: int    = 3
    lambda_tv: float = 1e-3
    lambda_l2: float = 1e-5
    img_size: int    = 64
    channels: int    = 1
    log_every: int   = 200
    verbose: bool    = True


def total_variation(x: torch.Tensor) -> torch.Tensor:
    """Anisotropic TV: sum of absolute differences between adjacent pixels."""
    diff_h = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    diff_w = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return diff_h + diff_w


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean()


@dataclass
class InversionResult:
    """Holds everything produced by attacking one target class."""
    target_class:    int
    reconstructed:   torch.Tensor
    confidence_curve: List[float]
    final_confidence: float
    predicted_class:  int
    top5_classes:     List[int]
    elapsed_seconds:  float


def _single_inversion(
    model: nn.Module,
    target_class: int,
    cfg: PixelInversionConfig,
    device: torch.device,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, List[float]]:
    """One gradient-ascent run from a single random initialisation."""
    if seed is not None:
        torch.manual_seed(seed)

    x = torch.randn(1, cfg.channels, cfg.img_size, cfg.img_size, device=device).mul(0.1)
    x.requires_grad_(True)

    optimizer = optim.Adam([x], lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()
    target = torch.tensor([target_class], device=device)

    history: List[float] = []
    best_confidence = -1.0
    best_x = x.detach().clone()

    for step in range(cfg.num_steps):
        optimizer.zero_grad()
        logits = model(x)
        loss = (criterion(logits, target)
                + cfg.lambda_tv * total_variation(x)
                + cfg.lambda_l2 * l2_norm(x))
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            x.clamp_(-1.0, 1.0)

        with torch.no_grad():
            conf = torch.softmax(logits, dim=1)[0, target_class].item()
        history.append(conf)

        if conf > best_confidence:
            best_confidence = conf
            best_x = x.detach().clone().cpu()

        if cfg.verbose and step % cfg.log_every == 0:
            print(f"    step {step:5d}/{cfg.num_steps} | loss={loss.item():.4f} | conf={conf:.4f}")

    return best_x, history


def run_pixel_inversion(
    model: nn.Module,
    target_class: int,
    cfg: PixelInversionConfig,
    device: torch.device,
) -> InversionResult:
    """Attack a single target class with optional random restarts."""
    t0 = time.time()
    best_result = None
    best_conf = -1.0

    for restart in range(cfg.restarts):
        if cfg.verbose:
            print(f"  [Person {target_class}] Restart {restart + 1}/{cfg.restarts}")
        x, history = _single_inversion(model, target_class, cfg, device, seed=restart * 42)
        final_conf = history[-1] if history else 0.0
        if final_conf > best_conf:
            best_conf = final_conf
            best_result = (x, history)

    best_x, best_history = best_result

    best_x_dev = best_x.to(device)
    with torch.no_grad():
        logits = model(best_x_dev)
        probs = torch.softmax(logits, dim=1)[0]
        predicted = logits.argmax(dim=1).item()
        top5 = probs.topk(5).indices.tolist()

    return InversionResult(
        target_class=target_class,
        reconstructed=best_x.cpu(),
        confidence_curve=best_history,
        final_confidence=best_conf,
        predicted_class=int(predicted),
        top5_classes=top5,
        elapsed_seconds=time.time() - t0,
    )


def run_full_attack(
    model: nn.Module,
    num_classes: int,
    cfg: PixelInversionConfig,
    device: torch.device,
    target_classes: Optional[List[int]] = None,
) -> List[InversionResult]:
    """Run the pixel-inversion attack for every target class."""
    targets = target_classes if target_classes is not None else list(range(num_classes))
    results = []
    for i, cls in enumerate(targets):
        print(f"\\n[{i+1}/{len(targets)}] Attacking class {cls} ...")
        r = run_pixel_inversion(model, cls, cfg, device)
        results.append(r)
        ok = "✓" if r.predicted_class == cls else "✗"
        print(f"  → final conf={r.final_confidence:.4f} | predicted={r.predicted_class} | success={ok}")
    return results
'''

# ============ SRC/UTILS/DATA_UTILS.PY ============
DATA_UTILS_PY = '''"""
Dataset utilities — reused across all notebooks.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder


TRAIN_TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def load_orl_dataset(
    data_dir: str,
    n_train_per_person: int = 6,
    n_test_per_person: int = 4,
    transform = None,
) -> Tuple[Subset, Subset, ImageFolder]:
    """
    Load the AT&T ORL face dataset and split it.
    First 6 images → train, last 4 → test.
    """
    if transform is None:
        transform = TRAIN_TRANSFORM

    full = ImageFolder(root=data_dir, transform=transform)
    num_classes = len(full.classes)

    train_idx, test_idx = [], []
    for cls in range(num_classes):
        idxs = [i for i, (_, lbl) in enumerate(full.samples) if lbl == cls]
        train_idx.extend(idxs[:n_train_per_person])
        test_idx.extend(idxs[n_train_per_person:n_train_per_person + n_test_per_person])

    return Subset(full, train_idx), Subset(full, test_idx), full


def images_by_class(dataset, num_classes: int) -> Dict[int, List[torch.Tensor]]:
    """Return dict class_id → [img_tensor, ...]."""
    grouped: Dict[int, List[torch.Tensor]] = {i: [] for i in range(num_classes)}
    for img, lbl in dataset:
        grouped[int(lbl)].append(img)
    return grouped
'''

# ============ SRC/UTILS/METRICS.PY ============
METRICS_PY = '''"""
Evaluation metrics for model inversion attacks.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import numpy as np


def compute_classification_metrics(results: list, k_values: List[int] = (1, 3, 5)) -> Dict[str, float]:
    """Compute top-k success rates and mean confidence."""
    n = len(results)
    metrics: Dict[str, float] = {}
    for k in k_values:
        hits = sum(r.target_class in r.top5_classes[:k] for r in results)
        metrics[f"top{k}_success_rate"] = hits / n
    metrics["mean_confidence"] = float(np.mean([r.final_confidence for r in results]))
    metrics["mean_elapsed_seconds"] = float(np.mean([r.elapsed_seconds for r in results]))
    return metrics


def mse(x: torch.Tensor, y: torch.Tensor) -> float:
    return (x - y).pow(2).mean().item()


def psnr(x: torch.Tensor, y: torch.Tensor, max_val: float = 2.0) -> float:
    err = mse(x, y)
    if err == 0:
        return float("inf")
    return 10 * np.log10(max_val**2 / err)


def extract_features(model: nn.Module, x: torch.Tensor, layer_name: str = "block3", 
                     device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Extract intermediate feature map using a forward hook."""
    features: List[torch.Tensor] = []
    def hook(module, input, output):
        features.append(output.detach().cpu())
    handle = getattr(model, layer_name).register_forward_hook(hook)
    with torch.no_grad():
        model(x.to(device))
    handle.remove()
    return features[0].flatten()


def feature_distance(model: nn.Module, recon: torch.Tensor, real_imgs: List[torch.Tensor],
                     layer_name: str = "block3", device: torch.device = torch.device("cpu")) -> float:
    """Average L2 distance in feature space."""
    f_recon = extract_features(model, recon, layer_name, device)
    dists = []
    for real in real_imgs:
        f_real = extract_features(model, real.unsqueeze(0), layer_name, device)
        dists.append((f_recon - f_real).pow(2).sum().sqrt().item())
    return float(np.mean(dists))


def full_evaluation(classifier: nn.Module, results: list, test_dataset, 
                    num_classes: int, device: torch.device) -> Dict:
    """Compute all metrics for a list of InversionResult objects."""
    from src.utils.data_utils import images_by_class
    
    real_by_class = images_by_class(test_dataset, num_classes)
    clf_metrics = compute_classification_metrics(results)

    mse_list, psnr_list, feat_dist_list = [], [], []
    for r in results:
        cls = r.target_class
        recon = r.reconstructed
        reals = real_by_class.get(cls, [])
        if not reals:
            continue
        real_tensor = torch.stack(reals).mean(0, keepdim=True)
        mse_list.append(mse(recon, real_tensor))
        psnr_list.append(psnr(recon, real_tensor))
        fd = feature_distance(classifier, recon, reals, device=device)
        feat_dist_list.append(fd)

    pixel_metrics = {
        "mean_mse": float(np.mean(mse_list)) if mse_list else 0,
        "mean_psnr_db": float(np.mean(psnr_list)) if psnr_list else 0,
        "mean_feature_dist": float(np.mean(feat_dist_list)) if feat_dist_list else 0,
    }
    return {**clf_metrics, **pixel_metrics}
'''

# ============ SRC/UTILS/VISUALIZATION.PY ============
VIZ_PY = '''"""
All plotting functions for the project.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch


def denorm_recon(x: torch.Tensor) -> np.ndarray:
    """Reconstructed images are in [-1,1]. Map to [0, 1] for display."""
    img = x.squeeze().cpu().numpy()
    return np.clip((img + 1) / 2, 0, 1)


def plot_confidence_curves(results: list, title: str = "Confidence during inversion",
                           max_curves: int = 10, figsize: tuple = (12, 5)):
    """Overlay confidence-vs-step curves for several target classes."""
    fig, ax = plt.subplots(figsize=figsize)
    show = results[:max_curves]
    cmap = plt.cm.tab10(np.linspace(0, 1, len(show)))

    for r, color in zip(show, cmap):
        label = f"P{r.target_class} {'✓' if r.predicted_class == r.target_class else '✗'}"
        ax.plot(r.confidence_curve, color=color, alpha=0.8, label=label)

    ax.set_xlabel("Optimisation step")
    ax.set_ylabel("Model confidence for target class")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def _color_border(ax, color: str, lw: float = 4):
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(lw)


def plot_attack_grid(results: list, test_dataset, num_classes: int,
                     num_examples: int = 10, real_per_row: int = 2,
                     figsize_per_col: float = 2.0):
    """Show reconstructed vs real images."""
    # Group real images by class
    real_by_class: Dict[int, list] = {i: [] for i in range(num_classes)}
    for img, lbl in test_dataset:
        real_by_class[int(lbl)].append(img)

    ok = [r for r in results if r.predicted_class == r.target_class]
    bad = [r for r in results if r.predicted_class != r.target_class]
    n_ok = min(num_examples // 2, len(ok))
    n_bad = min(num_examples - n_ok, len(bad))
    show = ok[:n_ok] + bad[:n_bad]

    cols = 1 + real_per_row
    width = figsize_per_col * cols
    height = figsize_per_col * len(show)

    fig, axes = plt.subplots(len(show), cols, figsize=(width, height))
    if len(show) == 1:
        axes = axes[np.newaxis, :]

    for row, r in enumerate(show):
        cls = r.target_class
        color = "green" if r.predicted_class == cls else "red"
        reals = real_by_class.get(cls, [])

        ax = axes[row, 0]
        ax.imshow(denorm_recon(r.reconstructed), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"RECON\\nP{cls} ({r.final_confidence:.2f})", fontsize=8)
        _color_border(ax, color)

        for col_offset in range(real_per_row):
            ax = axes[row, col_offset + 1]
            if col_offset < len(reals):
                ax.imshow(denorm_recon(reals[col_offset]), cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"REAL P{cls}", fontsize=8)
                _color_border(ax, color)
            else:
                ax.axis("off")

        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("Model Inversion Attack | Green = success Red = failure", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()
'''

def create_notebook_02():
    """Create notebook 02 as a proper .ipynb file"""
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 1: Imports & setup\n",
                    "import sys, os\n",
                    "sys.path.insert(0, os.path.abspath('..'))\n",
                    "\n",
                    "import torch\n",
                    "from src.models.classifier import load_classifier\n",
                    "from src.attacks.pixel_inversion import PixelInversionConfig, run_pixel_inversion, run_full_attack\n",
                    "from src.utils.data_utils import load_orl_dataset\n",
                    "from src.utils.metrics import full_evaluation\n",
                    "from src.utils.visualization import plot_confidence_curves, plot_attack_grid\n",
                    "\n",
                    "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                    "DATA_DIR = '../data/faces'\n",
                    "MODEL_PATH = '../models/face_classifier.pth'\n",
                    "NUM_CLASSES = 40\n",
                    "\n",
                    "print(f'Using device: {DEVICE}')"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 2: Load data & model\n",
                    "train_ds, test_ds, full_ds = load_orl_dataset(DATA_DIR)\n",
                    "classifier = load_classifier(MODEL_PATH, NUM_CLASSES, DEVICE)\n",
                    "print(f'Loaded {len(train_ds)} training images, {len(test_ds)} test images')\n",
                    "print('Classifier loaded and frozen.')"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 3: Quick test - Attack person 0 only\n",
                    "quick_cfg = PixelInversionConfig(\n",
                    "    num_steps=500,      # Fast test\n",
                    "    lr=0.05,\n",
                    "    restarts=1,         # Single restart for speed\n",
                    "    lambda_tv=1e-3,\n",
                    "    lambda_l2=1e-5,\n",
                    "    log_every=100,\n",
                    "    verbose=True\n",
                    ")\n",
                    "\n",
                    "result_0 = run_pixel_inversion(classifier, target_class=0, cfg=quick_cfg, device=DEVICE)\n",
                    "print(f'\\\\nResult: target=0 | predicted={result_0.predicted_class} | confidence={result_0.final_confidence:.4f}')"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 4: Visualize single result\n",
                    "plot_confidence_curves([result_0], title='Confidence - Person 0 (pixel attack)')"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 5: Full attack - all 40 people (THIS IS THE MAIN ATTACK)\n",
                    "full_cfg = PixelInversionConfig(\n",
                    "    num_steps=2000,     # More steps for better quality\n",
                    "    lr=0.05,\n",
                    "    restarts=3,         # Multiple restarts for best result\n",
                    "    lambda_tv=1e-3,\n",
                    "    lambda_l2=1e-5,\n",
                    "    log_every=500,\n",
                    "    verbose=True\n",
                    ")\n",
                    "\n",
                    "print('Starting full attack on all 40 people...')\n",
                    "print('This will take 10-30 minutes depending on your hardware.\\\\n')\n",
                    "\n",
                    "pixel_results = run_full_attack(\n",
                    "    model=classifier,\n",
                    "    num_classes=NUM_CLASSES,\n",
                    "    cfg=full_cfg,\n",
                    "    device=DEVICE\n",
                    ")"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 6: Visualize all confidence curves\n",
                    "plot_confidence_curves(pixel_results, title='Pixel Inversion - All 40 People', max_curves=40)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 7: Side-by-side comparison grid\n",
                    "plot_attack_grid(\n",
                    "    results=pixel_results,\n",
                    "    test_dataset=test_ds,\n",
                    "    num_classes=NUM_CLASSES,\n",
                    "    num_examples=10,\n",
                    "    real_per_row=2\n",
                    ")"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 8: Compute metrics\n",
                    "pixel_metrics = full_evaluation(\n",
                    "    classifier=classifier,\n",
                    "    results=pixel_results,\n",
                    "    test_dataset=test_ds,\n",
                    "    num_classes=NUM_CLASSES,\n",
                    "    device=DEVICE\n",
                    ")\n",
                    "\n",
                    "print('\\\\n=== Pixel Inversion Attack Metrics ===')\n",
                    "for k, v in pixel_metrics.items():\n",
                    "    print(f'{k:30s}: {v:.4f}')"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 9: Save results\n",
                    "import pickle\n",
                    "os.makedirs('../results', exist_ok=True)\n",
                    "with open('../results/pixel_inversion_results.pkl', 'wb') as f:\n",
                    "    pickle.dump({'results': pixel_results, 'metrics': pixel_metrics}, f)\n",
                    "print('Saved → results/pixel_inversion_results.pkl')"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    path = os.path.join(NOTEBOOKS_DIR, "02_pixel_inversion_attack.ipynb")
    with open(path, 'w') as f:
        json.dump(nb, f, indent=2)
    print(f"✓ Notebook: {path}")

def main():
    print("=" * 60)
    print("Setting up Model Inversion Attack Project")
    print("=" * 60)
    
    # Create directories
    for d in [SRC_DIR, MODELS_DIR, ATTACKS_DIR, UTILS_DIR, 
              os.path.join(BASE_DIR, "data"),
              os.path.join(BASE_DIR, "models"),
              os.path.join(BASE_DIR, "results"),
              NOTEBOOKS_DIR]:
        ensure_dir(d)
    
    # Create __init__.py files
    create_init_files()
    
    # Create Python modules
    write_file(os.path.join(MODELS_DIR, "classifier.py"), CLASSIFIER_PY)
    write_file(os.path.join(ATTACKS_DIR, "pixel_inversion.py"), PIXEL_INV_PY)
    write_file(os.path.join(UTILS_DIR, "data_utils.py"), DATA_UTILS_PY)
    write_file(os.path.join(UTILS_DIR, "metrics.py"), METRICS_PY)
    write_file(os.path.join(UTILS_DIR, "visualization.py"), VIZ_PY)
    
    # Create notebook 02
    create_notebook_02()
    
    print("\n" + "=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Ensure your model is at: project/models/face_classifier.pth")
    print("2. Ensure ORL dataset is at: project/data/faces/")
    print("3. Run: cd project/notebooks && jupyter notebook 02_pixel_inversion_attack.ipynb")

if __name__ == "__main__":
    main()