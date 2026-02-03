"""Prepare flattened Fashion-MNIST-14 tensors and dataset splits."""

import os
import random

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(seed: int = 42, num_test: int = 1000) -> None:
    """Write Fashion-MNIST tensors with a seeded test subset.

    Parameters
    ----------
    seed : int, optional
        Seed for the 90/10 train/validation split and test subset.
    num_test : int, optional
        Number of test examples retained from the official test set.
    """
    set_seed(seed)
    transform = transforms.Compose(
        [
            transforms.Resize(14),
            transforms.ToTensor(),
        ]
    )

    train_val_dataset = datasets.FashionMNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST("./data", train=False, download=True, transform=transform)

    num_train = len(train_val_dataset)
    num_val = int(num_train * 0.1)
    indices = torch.randperm(num_train).tolist()

    train_dataset = Subset(train_val_dataset, indices[num_val:])
    val_dataset = Subset(train_val_dataset, indices[:num_val])
    random_indices = torch.randperm(len(test_dataset))[:num_test]

    X_train = torch.stack([train_dataset[i][0].view(-1) for i in range(len(train_dataset))])
    y_train = torch.tensor([train_dataset[i][1] for i in range(len(train_dataset))])
    X_val = torch.stack([val_dataset[i][0].view(-1) for i in range(len(val_dataset))])
    y_val = torch.tensor([val_dataset[i][1] for i in range(len(val_dataset))])
    X_test = torch.stack([test_dataset[i][0].view(-1) for i in random_indices])
    y_test = torch.tensor([test_dataset[i][1] for i in random_indices])

    out_dir = "data/fmnist_14"
    os.makedirs(out_dir, exist_ok=True)
    torch.save(X_train, f"{out_dir}/X_train.pt")
    torch.save(y_train, f"{out_dir}/y_train.pt")
    torch.save(X_val, f"{out_dir}/X_val.pt")
    torch.save(y_val, f"{out_dir}/y_val.pt")
    torch.save(X_test, f"{out_dir}/X_test.pt")
    torch.save(y_test, f"{out_dir}/y_test.pt")
    print(f"Saved tensors to {out_dir}")


if __name__ == "__main__":
    import sys

    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    main(seed)
