"""
Dataset utilities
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
