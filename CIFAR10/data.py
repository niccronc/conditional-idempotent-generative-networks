"""Picklable CIFAR-10 transforms and DataLoader builders."""

from typing import List, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, RandomHorizontalFlip, ToTensor

from common.transforms import AddGaussianNoise, RescaleToMinusOneOne


def build_cifar10_transforms(
    noise_std: float = 0.0,
    horizontal_flip: bool = True,
) -> Tuple[Compose, Compose]:
    """Return ``(train_transform, val_transform)`` using picklable callables.

    Args:
        noise_std: Optional Gaussian noise std added to training images in ``[-1, 1]``
            (default ``0.0`` disables noise injection).
        horizontal_flip: Whether to apply ``RandomHorizontalFlip(p=0.5)`` during training.
    """
    rescale = RescaleToMinusOneOne()

    train_steps: List[object] = []
    if horizontal_flip:
        train_steps.append(RandomHorizontalFlip(p=0.5))
    train_steps.extend([ToTensor(), rescale])
    if noise_std > 0.0:
        train_steps.append(AddGaussianNoise(std=noise_std))

    train_transform = Compose(train_steps)
    val_transform = Compose([ToTensor(), rescale])
    return train_transform, val_transform


def create_cifar10_dataloaders(
    batch_size: int,
    num_workers: int = 0,
    download: bool = False,
    data_root: str = "cifar10",
    noise_std: float = 0.0,
    horizontal_flip: bool = True,
    drop_last_train: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Build train and validation CIFAR-10 DataLoaders shared by CIGN and vanilla IGN."""
    train_transform, val_transform = build_cifar10_transforms(
        noise_std=noise_std,
        horizontal_flip=horizontal_flip,
    )

    train_dataset = CIFAR10(
        root=data_root,
        train=True,
        download=download,
        transform=train_transform,
    )
    val_dataset = CIFAR10(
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
