"""Cancer-type and grade labels for the IMC tissues of cords2024cancer.

The labels are only used to evaluate embeddings after acquisition.
"""

from dataclasses import dataclass
import json
from pathlib import Path

from omegaconf import OmegaConf
import pandas as pd

from .splits import load_splits


# Labels excluded by the spora-bench task definitions (commit 515173e).
EXCLUDED_LABELS = {
    "cancer_type": (
        "nan", "NSCLC", "Mesotheliom", "Basaloides Ca",
        "Large cell neuroendocrine carcinoma", "Large cell carcinoma",
        "Adeno squamous cell carcinoma", "None",
    ),
    "grade": ("nan", "None"),
}


@dataclass(frozen=True)
class TissueTargets:
    """Labels of one task for every tissue in the cohort.

    Attributes
    ----------
    name : str
        Task name.
    class_names : tuple of str
        Class name of each integer target.
    table : pandas.DataFrame
        One row per tissue, with ``tissue_id``, ``patient_id``, ``split``,
        ``source_split``, ``label`` and ``target``. Unlabelled tissues have a
        missing target.
    """

    name: str
    class_names: tuple[str, ...]
    table: pd.DataFrame

    def align(self, tissue_ids):
        """Return the labelled tissues among ``tissue_ids``, in that order.

        The ``embedding_index`` column gives each row's position in
        ``tissue_ids``.
        """
        ids = list(tissue_ids)
        # .loc would silently return repeated IDs twice.
        if len(set(ids)) != len(ids):
            raise ValueError("Embedding tissue IDs must be unique.")
        indexed = self.table.set_index("tissue_id", drop=False)
        aligned = indexed.loc[ids].reset_index(drop=True)
        aligned.insert(0, "embedding_index", range(len(ids)))
        aligned = aligned.loc[aligned.target.notna()].copy()
        aligned["target"] = aligned.target.astype("int64")
        return aligned.reset_index(drop=True)


def _metadata(data_dir):
    path = Path(data_dir) / "metadata/tissues.parquet"
    table = pd.read_parquet(path)
    # Other modalities can share tissue IDs with the IMC tissues.
    table = table.loc[(table.dataset == "cords2024cancer") & (table.modality == "imc")].copy()
    if table.empty:
        raise ValueError("No cords2024cancer IMC tissues found in metadata.")
    for column in ("tissue_id", "patient_id", "split"):
        if table[column].isna().any() or table[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Cords metadata must have nonempty {column} values.")
        table[column] = table[column].astype(str)
    if table.tissue_id.duplicated().any():
        raise ValueError("Duplicate IMC tissue IDs in Cords metadata.")
    if not set(table.split) <= {"train", "val", "test"}:
        raise ValueError("Cords metadata split must be train, val or test.")
    if (table.groupby("patient_id").split.nunique() > 1).any():
        raise ValueError("A patient appears in multiple source metadata splits.")
    table["source_split"] = table.split
    return table.reset_index(drop=True)


def load_tasks(data_dir, splits_file=None, tasks=("cancer_type", "grade")):
    """Load task labels from the dataset metadata.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        Dataset root containing ``metadata/tissues.parquet``.
    splits_file : str or pathlib.Path, optional
        Split file of the acquisition run. Without it, the dataset's own
        train/test split is used.
    tasks : sequence of {'cancer_type', 'grade'}, optional
        Tasks to load.

    Returns
    -------
    dict of str to TissueTargets
        Labels for each task.

    Notes
    -----
    Class IDs are assigned to the sorted labels of all IMC tissues, so they
    do not depend on the split file.
    """
    metadata = _metadata(data_dir)
    manifest = None if splits_file is None else load_splits(splits_file)
    if manifest is not None:
        patients = metadata.set_index("tissue_id").loc[manifest.tissue_id, "patient_id"].tolist()
        if patients != manifest.patient_id.tolist():
            raise ValueError("Patient ID mismatch between split manifest and Cords metadata.")

    results = {}
    for task in tasks:
        labels = metadata[task].astype(str)
        # Missing values may be real nulls or the strings "nan" and "None".
        valid = metadata[task].notna() & ~labels.isin(EXCLUDED_LABELS[task])
        classes = tuple(sorted(labels.loc[valid].unique()))
        table = metadata[["tissue_id", "patient_id", "split", "source_split"]].copy()
        table["label"] = labels.where(valid, None)
        table["target"] = table.label.map({label: i for i, label in enumerate(classes)}).astype("Int64")
        if manifest is not None:
            table = table.set_index("tissue_id").loc[manifest.tissue_id].reset_index()
            table["split"] = manifest.split.tolist()
        results[task] = TissueTargets(task, classes, table)
    return results


def prepare_tasks(data_dir, output_dir="runs/virtues/cords2024cancer/tasks", splits_file=None,
                  tasks=("cancer_type", "grade")):
    """Write the task labels to CSV files.

    Writes ``cohort.csv`` (all tissues, without labels), one ``<task>.csv``
    per task with the labelled tissues, ``targets.json`` with class names
    and counts, and ``config.yaml`` with the arguments.

    Parameters
    ----------
    data_dir, splits_file, tasks
        See :func:`load_tasks`.
    output_dir : str or pathlib.Path, optional
        Output directory.

    Returns
    -------
    pathlib.Path
        ``output_dir``.
    """
    targets = load_tasks(data_dir, splits_file=splits_file, tasks=tasks)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = {"tasks": {}}
    cohort = next(iter(targets.values())).table[["tissue_id", "patient_id", "split", "source_split"]]
    cohort.to_csv(root / "cohort.csv", index=False)
    for task, target in targets.items():
        labeled = target.table.loc[target.table.target.notna()]
        labeled.to_csv(root / f"{task}.csv", index=False)
        report["tasks"][task] = {
            "label_col": task, "class_names": list(target.class_names),
            "excluded_classes": list(EXCLUDED_LABELS[task]),
            "n_labeled": len(labeled), "n_excluded": len(cohort) - len(labeled),
            "class_counts": labeled.label.value_counts().to_dict(),
            "split_counts": labeled.split.value_counts().to_dict(),
        }
    (root / "targets.json").write_text(json.dumps(report, indent=2) + "\n")
    OmegaConf.save(OmegaConf.create({
        "data_dir": str(Path(data_dir).resolve()), "output_dir": str(root.resolve()),
        "splits_file": None if splits_file is None else str(Path(splits_file).resolve()),
        "tasks": list(tasks),
    }), root / "config.yaml")
    for task, target in report["tasks"].items():
        print(f"{task}: {target['n_labeled']} labeled tissues, classes={target['class_names']}")
    return root
