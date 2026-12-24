from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_mnist(
    root: str | Path = "./data",
    train: bool = True,
    binarized: bool = False,
    max_samples: int | None = None,
    seed: int = 5494,
):
    """Load MNIST. `binarized=True` uses x>0.5; GAN uses the original [0,1] data."""
    transform_list = [transforms.ToTensor()]
    if binarized:
        transform_list.append(transforms.Lambda(lambda x: (x >= 0.5).float()))
    dataset = datasets.MNIST(root=str(root), train=train, download=True,
                              transform=transforms.Compose(transform_list))
    if max_samples is not None and max_samples < len(dataset):
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(dataset), generator=generator)[:max_samples].tolist()
        dataset = Subset(dataset, indices)
    return dataset


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int = 0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=False)

