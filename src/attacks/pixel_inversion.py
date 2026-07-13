"""
Pixel-level Model Inversion Attack
"""

from __future__ import annotations

import time
from dataclasses import dataclass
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


def total_variation(x: torch.Tensor) -> torch.Tensor:
    """Anisotropic TV: sum of absolute differences between adjacent pixels."""
    diff_h = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    diff_w = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return diff_h + diff_w


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean()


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
        print(f"\n[{i+1}/{len(targets)}] Attacking class {cls} ...")
        r = run_pixel_inversion(model, cls, cfg, device)
        results.append(r)
        ok = "✓" if r.predicted_class == cls else "✗"
        print(f"  → final conf={r.final_confidence:.4f} | predicted={r.predicted_class} | success={ok}")
    return results
