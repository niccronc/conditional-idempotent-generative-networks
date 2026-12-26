"""Picklable MNIST transforms and optimized DataLoader builders."""

from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, ToTensor

from common.transforms import AddGaussianNoise, RescaleToMinusOneOne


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
