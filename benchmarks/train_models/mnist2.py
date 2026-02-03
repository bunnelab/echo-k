"""MNIST-14 training entry point and image model exports."""

import os
import sys

from benchmarks.train_models import image
from benchmarks.train_models.image import (
    FastMaskedDecoder, FastMaskedEncoder, LinearProbe, MaskedAutoencoder,
    create_random_mask, evaluate,
)
from benchmarks.utils import set_seed


class Config(image.Config):
    """MNIST-14 architecture and training defaults."""


seed = 42


def get_dataloaders(config):
    from benchmarks.create_data.image_tensors import prepare_image_tensors
    return prepare_image_tensors(config, "mnist_14")


def load_tensors():
    return image.load_tensors("mnist_14")


def train_autoencoder(model, X_train, y_train, X_val, y_val, config):
    return image.train_autoencoder(
        model, X_train, y_train, X_val, y_val, config,
        checkpoint_dir=f"checkpoints/mnist_14/seed_{seed}",
    )


def train_probe(encoder, probe, X_train, y_train, X_val, y_val, config):
    return image.train_probe(
        encoder, probe, X_train, y_train, X_val, y_val, config,
        checkpoint_dir=f"checkpoints/mnist_14/seed_{seed}",
    )


def visualize(model, X_test, y_test, config, num_images=6, num_observed=20):
    return image.visualize(
        model, X_test, y_test, config, num_images, num_observed,
        output_path="masked_reconstruction.png",
    )


def plot_accuracy(results):
    return image.plot_accuracy(
        results, output_path="accuracy_vs_features.png",
    )


def main():
    image.run(Config(), "mnist_14", seed)


if __name__ == "__main__":
    seed = sys.argv[1] if len(sys.argv) > 1 else 42
    set_seed(int(seed))
    print(f"Using seed: {seed}")
    os.makedirs(f"checkpoints/mnist_14/seed_{seed}", exist_ok=True)
    main()
