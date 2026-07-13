"""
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


def images_by_class(dataset, num_classes: int) -> Dict[int, List[torch.Tensor]]:
    """Return dict class_id → [img_tensor, ...]."""
    grouped: Dict[int, List[torch.Tensor]] = {i: [] for i in range(num_classes)}
    for img, lbl in dataset:
        grouped[int(lbl)].append(img)
    return grouped