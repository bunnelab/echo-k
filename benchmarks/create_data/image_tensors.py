"""Prepare missing image tensors using the training process RNG state."""

import os

import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms


def prepare_image_tensors(config, dataset_name, num_test=None):
    """Create image splits without reseeding the current RNG streams.

    Parameters
    ----------
    config : object
        Configuration with ``img_size`` and ``val_split`` attributes.
    dataset_name : {'mnist_14', 'fmnist_14'}
        Dataset to download and prepare.
    num_test : int or None, optional
        Size of a random test subset; None retains the full test set.

    Returns
    -------
    tuple of torch.Tensor
        Training, validation and test feature/label pairs, in that order.
        These six tensors are also written to ``data/<dataset_name>/``.

    Notes
    -----
    This training fallback samples test indices after materializing train
    and validation tensors. The standalone preparation entry points own
    their separate seeding and sampling order.
    """
    if dataset_name == "mnist_14":
        dataset_class = datasets.MNIST
    elif dataset_name == "fmnist_14":
        dataset_class = datasets.FashionMNIST
    else:
        raise ValueError(f"Unsupported image dataset: {dataset_name}")
    transform = transforms.Compose([
        transforms.Resize(config.img_size),
        transforms.ToTensor(),
    ])

    train_val_dataset = dataset_class('./data', train=True, download=True, transform=transform)
    test_dataset = dataset_class('./data', train=False, download=True, transform=transform)

    num_train = len(train_val_dataset)
    num_val = int(num_train * config.val_split)
    indices = torch.randperm(num_train).tolist()

    train_dataset = Subset(train_val_dataset, indices[num_val:])
    val_dataset = Subset(train_val_dataset, indices[:num_val])

    print("Converting to tensors...")
    X_train = torch.stack([train_dataset[i][0].view(-1) for i in range(len(train_dataset))])
    y_train = torch.tensor([train_dataset[i][1] for i in range(len(train_dataset))])
    X_val = torch.stack([val_dataset[i][0].view(-1) for i in range(len(val_dataset))])
    y_val = torch.tensor([val_dataset[i][1] for i in range(len(val_dataset))])
    # In the training fallback, this draw historically follows materialization
    # of train/val tensors. Do not reseed here or move the draw earlier.
    test_indices = range(len(test_dataset)) if num_test is None else torch.randperm(len(test_dataset))[:num_test]
    X_test = torch.stack([test_dataset[i][0].view(-1) for i in test_indices])
    y_test = torch.tensor([test_dataset[i][1] for i in test_indices])

    os.makedirs(f"data/{dataset_name}", exist_ok=True)
    torch.save(X_train, f"data/{dataset_name}/X_train.pt")
    torch.save(y_train, f"data/{dataset_name}/y_train.pt")
    torch.save(X_val, f"data/{dataset_name}/X_val.pt")
    torch.save(y_val, f"data/{dataset_name}/y_val.pt")
    torch.save(X_test, f"data/{dataset_name}/X_test.pt")
    torch.save(y_test, f"data/{dataset_name}/y_test.pt")
    print(f"Saved tensors to data/{dataset_name}/")

    return X_train, y_train, X_val, y_val, X_test, y_test
