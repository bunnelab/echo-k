"""Tissue loading through spora-io for a fixed marker panel."""

from dataclasses import dataclass
from pathlib import Path

from .splits import load_splits
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TissueSample:
    """One tissue, with channels in panel order."""
    tissue_id: str
    image: torch.Tensor  # C, H, W; standardized by spora-io
    channel_ids: torch.Tensor  # indices into the model's marker embedding table
    cell_mask: torch.Tensor  # H, W; 0 is background
    marker_names: tuple[str, ...]


def marker_index(embedding_dir):
    """Map each UniProt ID to its row in the model's marker embedding table.

    VirTues loads the ``[UniProtID].pt`` files in sorted order.
    """
    paths = sorted(Path(embedding_dir).glob("*.pt"))
    return {path.stem: i for i, path in enumerate(paths)}


class NSCLCTissues(Dataset):
    """Tissues of one split, in the order of the split file.

    Parameters
    ----------
    dataset : spora_io.MultiplexImagingDataset
        Source of images and cell segmentations.
    split_table : pandas.DataFrame
        Output of :func:`load_splits`.
    split : {'train', 'val', 'test'}
        Split to load.
    markers : sequence of str
        Marker panel, as spora ``channel_name`` values.
    embedding_dir : str or pathlib.Path
        Directory of marker embeddings.
    """

    def __init__(self, dataset, split_table, split, markers, embedding_dir):
        self.dataset = dataset
        self.markers = tuple(markers)
        if len(set(self.markers)) != len(self.markers):
            raise ValueError("Marker names in the panel must be unique.")
        self.marker_index = marker_index(embedding_dir)
        self.tissue_ids = split_table.loc[split_table.split == split, "tissue_id"].tolist()
        available = set(map(str, dataset.get_tissue_ids()))
        missing = set(self.tissue_ids) - available
        if missing:
            raise ValueError(f"Split {split} contains unavailable tissues: {sorted(missing)}")

    def __len__(self):
        return len(self.tissue_ids)

    def __getitem__(self, index):
        tissue_id = self.tissue_ids[index]
        tissue = self.dataset.get_tissue(tissue_id, kind="uniprot_filtered", preprocess=True)
        names = list(map(str, tissue.channel_names))
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate channel names in tissue {tissue_id}")
        missing = set(self.markers) - set(names)
        if missing:
            raise ValueError(f"Tissue {tissue_id} is missing panel markers: {sorted(missing)}")
        positions = [names.index(name) for name in self.markers]
        protein_ids = [str(tissue.uniprot_ids[i]) for i in positions]
        image = torch.as_tensor(tissue.image, dtype=torch.float32)[positions]
        cell_mask = torch.as_tensor(self.dataset.get_cell_instance_mask(tissue_id).mask).long()
        if image.ndim != 3 or cell_mask.shape != image.shape[-2:]:
            raise ValueError(f"Image and cell segmentation do not align for {tissue_id}")
        if not torch.isfinite(image).all():
            raise ValueError(f"Non-finite intensities in tissue {tissue_id}")
        return TissueSample(
            tissue_id, image,
            torch.tensor([self.marker_index[uid] for uid in protein_ids], dtype=torch.long),
            cell_mask, self.markers,
        )


def load_datasets(config):
    """Load the train, val and test splits given in the config."""
    from spora_io import MultiplexImagingDataset

    table = load_splits(config.data.splits_file)
    dataset = MultiplexImagingDataset(**dict(config.data.spora))
    # The split file's patient IDs must match the dataset metadata.
    metadata = dataset.tissue_modality_metadata
    for row in table.itertuples():
        if row.tissue_id in metadata.index:
            patients = metadata.loc[[row.tissue_id], "patient_id"].astype(str).unique()
            if len(patients) != 1 or patients[0] != row.patient_id:
                raise ValueError(f"Patient ID mismatch for tissue {row.tissue_id}")
    return {
        split: NSCLCTissues(dataset, table, split, config.data.markers, config.model.marker_embeddings_dir)
        for split in ("train", "val", "test")
    }
