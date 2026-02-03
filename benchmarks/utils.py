"""Dataset loading and seeding for the benchmarks."""

import random
import numpy as np
import torch
from pathlib import Path

def set_seed(seed):
    """Seed Python, NumPy and PyTorch, and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(dataset_name):
    """Load the prepared tensors from ``data/<dataset_name>/``.

    Parameters
    ----------
    dataset_name : {'mnist_14', 'fmnist_14', 'miniboone'}
        Dataset to load.

    Returns
    -------
    train, val, test : tuple of torch.Tensor
        ``(X, y)`` for each split.
    num_classes : int
        Number of classes in the training labels.
    """
    base_path = Path("data") / dataset_name
    X_train = torch.load(base_path / "X_train.pt")
    y_train = torch.load(base_path / "y_train.pt")
    X_val = torch.load(base_path / "X_val.pt")
    y_val = torch.load(base_path / "y_val.pt")
    X_test = torch.load(base_path / "X_test.pt")
    y_test = torch.load(base_path / "y_test.pt")

    num_classes = len(torch.unique(y_train))
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), num_classes
