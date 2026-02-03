"""Prepare the 20-feature MiniBooNE dataset.

From the raw UCI file, seed 4903 gives 65,499 training, 10,000 validation
and 1,000 test examples. The empirical CDF is fitted on the training split.
"""

import os
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import torch

from benchmarks.create_data.empirical_cdf import EmpiricalCDF


DEFAULT_SEED = 4903
VAL_SIZE = 10_000
TEST_SIZE = 1_000
# Original fixed XGBoost-selected columns; do not rerank or reorder them.
FEATURE_INDICES = [2, 3, 6, 14, 15, 17, 20, 21, 22, 23, 25, 26, 29, 34, 39, 40, 41, 42, 43, 44]
CDF_SETTINGS = {"num_bins": 200, "size_normal": 1e-5, "ratio_uniform": 0.05}
DATA_URL = "https://archive.ics.uci.edu/static/public/199/miniboone+particle+identification.zip"
RAW_FILENAME = "MiniBooNE_PID.txt"
FILE_MAP = {
    "X_train_cdf.pt": "X_train.pt",
    "X_val_cdf.pt": "X_val.pt",
    "X_test_cdf.pt": "X_test.pt",
    "y_train.pt": "y_train.pt",
    "y_val.pt": "y_val.pt",
    "y_test.pt": "y_test.pt",
}


def download_raw_data(directory: Path) -> Path:
    """Download and extract the UCI archive, unless the raw file is already there."""
    directory.mkdir(parents=True, exist_ok=True)
    raw_path = directory / RAW_FILENAME
    if raw_path.is_file():
        return raw_path
    archive_path = directory / "miniboone.zip"
    if not archive_path.is_file():
        # Download to a temporary file so that an interrupted download is not reused.
        temporary = archive_path.with_suffix(".download")
        print(f"Downloading MiniBooNE from {DATA_URL}")
        try:
            with urlopen(DATA_URL, timeout=60) as response, temporary.open("wb") as target:
                shutil.copyfileobj(response, target)
            temporary.replace(archive_path)
        finally:
            temporary.unlink(missing_ok=True)
    temporary = raw_path.with_suffix(".tmp")
    try:
        with ZipFile(archive_path) as archive, archive.open(RAW_FILENAME) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        temporary.replace(raw_path)
    finally:
        temporary.unlink(missing_ok=True)
    return raw_path


def load_raw_data(raw_path: Path):
    """Read the raw file, keep the 20-feature panel and subsample the background.

    All signal events are kept. The background events are shuffled with the
    global NumPy RNG, and the first ``round(n_signal, -4)`` are kept.

    Parameters
    ----------
    raw_path : pathlib.Path
        UCI file: a line with the signal and background counts, then one
        row of 50 features per event, signal first.

    Returns
    -------
    features : torch.Tensor of float32, shape (n_samples, 20)
        Signal events followed by the kept background events.
    labels : torch.Tensor of int64, shape (n_samples,)
        1 for signal and 0 for background.
    """
    with raw_path.open() as stream:
        n_signal, n_background = map(int, stream.readline().split())
    raw = pd.read_csv(raw_path, sep=r"\s+", skiprows=1, header=None).to_numpy()
    if raw.shape != (n_signal + n_background, 50):
        raise ValueError("MiniBooNE data must match the header counts and contain 50 raw columns.")
    if not np.isfinite(raw).all():
        raise ValueError("MiniBooNE raw data contains nonfinite values.")
    background = raw[n_signal:]
    background = background[np.random.permutation(n_background)]
    background = background[:round(n_signal, -4)]
    # Convert to float32 before selecting columns, as in the original script.
    x = torch.tensor(np.concatenate([raw[:n_signal], background], axis=0)).float()
    y = torch.cat([torch.ones(n_signal, dtype=torch.long), torch.zeros(len(background), dtype=torch.long)])
    return x[:, FEATURE_INDICES], y


def save_config(output_dir: Path, config: dict) -> None:
    """Save the preparation settings to ``preparation.yaml``."""
    OmegaConf.save(OmegaConf.create(config), output_dir / "preparation.yaml")


def import_processed(source_dir: str, output_dir: Path) -> None:
    """Copy already processed tensors to ``output_dir``."""
    source = Path(source_dir)
    # Check all files first so that a missing one does not leave a partial copy.
    for name in FILE_MAP:
        if not (source / name).is_file():
            raise FileNotFoundError(f"Missing required MiniBooNE file: {source / name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for original, destination in FILE_MAP.items():
        shutil.copy2(source / original, output_dir / destination)
    save_config(output_dir, {"mode": "import", "source_dir": str(source.resolve())})


def main(source_dir: str | None = None, *, seed: int = DEFAULT_SEED,
         raw_path: str | None = None, output_dir: str = "data/miniboone") -> None:
    """Prepare MiniBooNE from the raw file, or copy already processed tensors.

    Parameters
    ----------
    source_dir : str, optional
        Directory of processed tensors to copy unchanged.
    seed : int, optional
        Seed for subsampling and splitting the raw data.
    raw_path : str, optional
        Raw UCI file. If neither ``source_dir`` nor ``raw_path`` is given,
        the file is downloaded.
    output_dir : str, optional
        Output directory for the six tensors and ``preparation.yaml``.
    """
    output = Path(output_dir)
    if source_dir is not None:
        if raw_path is not None:
            raise ValueError("Choose either raw_path or source_dir, not both.")
        import_processed(source_dir, output)
    else:
        raw = Path(raw_path) if raw_path is not None else download_raw_data(output / "raw")
        np.random.seed(seed)
        torch.manual_seed(seed)
        x, y = load_raw_data(raw)
        train_size = len(x) - VAL_SIZE - TEST_SIZE
        # A negative train_size would make the splits overlap.
        if train_size < CDF_SETTINGS["num_bins"]:
            raise ValueError("Not enough MiniBooNE rows for the training/validation/test split.")
        # Keep Torch's split permutation before the CDF's Gaussian/uniform draws.
        indices = torch.randperm(len(x))
        split_indices = {"train": indices[:train_size],
                         "val": indices[train_size:train_size + VAL_SIZE],
                         "test": indices[train_size + VAL_SIZE:]}
        transform = EmpiricalCDF(**CDF_SETTINGS)
        transform.fit(x[split_indices["train"]])
        features = {split: transform.transform(x[ids]) for split, ids in split_indices.items()}
        if not all(torch.isfinite(values).all() for values in features.values()):
            raise ValueError("MiniBooNE CDF preprocessing produced nonfinite values.")
        output.mkdir(parents=True, exist_ok=True)
        for split, ids in split_indices.items():
            torch.save(features[split], output / f"X_{split}.pt")
            torch.save(y[ids], output / f"y_{split}.pt")
        save_config(output, {"mode": "raw", "seed": seed, "raw_path": str(raw.resolve()),
                             "feature_indices": FEATURE_INDICES,
                             "split_sizes": {split: len(ids) for split, ids in split_indices.items()},
                             "cdf": CDF_SETTINGS})

    sample = torch.load(output / "X_train.pt", map_location="cpu", weights_only=True)
    print(f"Saved MiniBooNE tensors to {output} with training shape {tuple(sample.shape)}")


if __name__ == "__main__":
    import sys

    options = sys.argv[1:]
    if options and options[0] in {"-h", "--help"}:
        print(__doc__)
        print("Usage: python -m benchmarks.create_data.create_miniboone [seed=4903] "
              "[raw_path=MiniBooNE_PID.txt | source_dir=<prepared_dir>] [output_dir=data/miniboone]")
        raise SystemExit(0)
    if options and "=" not in options[0]:
        options[0] = f"source_dir={options[0]}"  # Original positional prepared-directory interface.
    config = OmegaConf.from_dotlist(options)
    if "source_dir" not in config and "raw_path" not in config and os.environ.get("MINIBOONE_SOURCE"):
        config.source_dir = os.environ["MINIBOONE_SOURCE"]
    main(**OmegaConf.to_container(config, resolve=True))
