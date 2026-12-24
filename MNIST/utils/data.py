"""Picklable MNIST transforms and optimized DataLoader builders."""

from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, ToTensor


class RescaleToMinusOneOne:
    """Rescale tensor values from ``[0, 1]`` to ``[-1, 1]`` (multiprocessing-safe)."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - 0.5) * 2.0


class AddGaussianNoise:
    """Add i.i.d. Gaussian noise and optionally clamp to ``clamp_range``."""

    def __init__(
        self,
        std: float = 0.15,
        clamp_range: Optional[Tuple[float, float]] = (-1.0, 1.0),
    ):
        self.std = std
        self.clamp_range = clamp_range

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        noisy = x + torch.randn_like(x) * self.std
        if self.clamp_range is not None:
            noisy = noisy.clamp(min=self.clamp_range[0], max=self.clamp_range[1])
        return noisy


def build_mnist_transforms(noise_std: float = 0.15) -> Tuple[Compose, Compose]:
    """Return ``(train_transform, val_transform)`` using picklable callables."""
    rescale = RescaleToMinusOneOne()
    train_transform = Compose([ToTensor(), rescale, AddGaussianNoise(std=noise_std)])
    val_transform = Compose([ToTensor(), rescale])
    return train_transform, val_transform


def create_mnist_dataloaders(
    batch_size: int,
    num_workers: int = 0,
    download: bool = False,
    data_root: str = "mnist",
    noise_std: float = 0.15,
    drop_last_train: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Build train and validation MNIST DataLoaders shared by CIGN and vanilla IGN."""
    train_transform, val_transform = build_mnist_transforms(noise_std=noise_std)

    train_dataset = MNIST(
        root=data_root,
        train=True,
        download=download,
        transform=train_transform,
    )
    val_dataset = MNIST(
        root=data_root,
        train=False,
        download=download,
        transform=val_transform,
    )

    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last_train,
        pin_memory=pin_memory,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
    )
    return train_loader, val_loader
