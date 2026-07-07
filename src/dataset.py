import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

DATA_DIR = Path("data/PlantVillage")


def get_transforms(phase):
    """
    Training uses augmentation to reduce overfitting.
    Validation uses deterministic preprocessing only.
    """
    if phase == "train":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_dataloaders(batch_size=32, val_split=0.2, seed=42, num_workers=None):
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_DIR}. Download PlantVillage into that folder first."
        )

    if num_workers is None:
        num_workers = 0 if os.name == "nt" else 2

    full_dataset = datasets.ImageFolder(DATA_DIR)
    classes = full_dataset.classes

    n = len(full_dataset)
    val_size = int(n * val_split)
    train_size = n - val_size

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=generator,
    )

    train_ds = datasets.ImageFolder(DATA_DIR, transform=get_transforms("train"))
    val_ds = datasets.ImageFolder(DATA_DIR, transform=get_transforms("val"))

    train_loader = DataLoader(
        Subset(train_ds, train_subset.indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        Subset(val_ds, val_subset.indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    print(f"Classes: {len(classes)}")
    print(f"Train: {len(train_subset):,} | Val: {len(val_subset):,}")
    return train_loader, val_loader, classes
