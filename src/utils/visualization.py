"""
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
        ax.set_title(f"RECON\nP{cls} ({r.final_confidence:.2f})", fontsize=8)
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


def plot_metrics_comparison(metrics_dict: Dict[str, Dict[str, float]], 
                           metric_keys: Optional[List[str]] = None,
                           figsize: tuple = (14, 5)):
    """Bar chart comparing metrics across multiple attack configurations."""
    pass
