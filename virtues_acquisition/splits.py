"""Train/val/test split file."""

import pandas as pd


def load_splits(path):
    """Read and check a split file.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV with ``tissue_id``, ``patient_id`` and ``split`` columns. Every
        tissue appears once, every patient belongs to one split, and the
        splits are ``train``, ``val`` and ``test``.

    Returns
    -------
    pandas.DataFrame
        The CSV with all values as strings.
    """
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["tissue_id", "patient_id", "split"]
    if table[required].eq("").any().any():
        raise ValueError("Split CSV must contain nonempty tissue, patient and split IDs.")
    if table.tissue_id.duplicated().any():
        raise ValueError("A tissue must appear exactly once in the split CSV.")
    if set(table.split) != {"train", "val", "test"}:
        raise ValueError("Split CSV must contain train, val and test, with no other split names.")
    if (table.groupby("patient_id").split.nunique() > 1).any():
        raise ValueError("A patient appears in multiple splits.")
    return table
