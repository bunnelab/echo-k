"""Tissue embeddings from a frozen VirTues model."""

from pathlib import Path

import torch

from common.representations import FrozenRepresentation, observation_mask


class VirTuesRepresentation(FrozenRepresentation):
    """Tissue embeddings from a frozen VirTues model.

    The image is split into overlapping tiles. Each patch token is assigned
    to the cells it overlaps, weighted by the number of overlapping pixels,
    and the tissue embedding is the mean over cells.

    Parameters
    ----------
    model : MultiplexVirtues
        Pretrained VirTues model.
    device : str, optional
        Device for the encoder.
    tile_size, stride : int, optional
        Tile size and step in pixels.
    batch_size : int, optional
        Tiles per encoder call.
    """

    def __init__(self, model, *, device="cuda", tile_size=128, stride=42, batch_size=32):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.patch_size = int(model.encoder.patch_size)
        self.embedding_dim = int(model.encoder.model_dim)
        self.tile_size, self.stride, self.batch_size = int(tile_size), int(stride), int(batch_size)
        if self.tile_size <= 0 or self.tile_size % self.patch_size:
            raise ValueError("tile_size must be a positive multiple of the encoder patch size.")
        # A stride larger than the tile would leave parts of the image unseen.
        if not 0 < self.stride <= self.tile_size or self.batch_size < 1:
            raise ValueError("Require 0 < stride <= tile_size and batch_size >= 1.")

    @torch.no_grad()
    def embed(self, sample):
        """Embed a tissue from all markers in the panel."""
        return self.partial_embed(sample, torch.ones(len(sample.marker_names), dtype=torch.bool))

    @torch.no_grad()
    def partial_embed(self, sample, observed):
        """Embed a tissue from the observed markers only.

        Parameters
        ----------
        sample : TissueSample
            Tissue to embed.
        observed : array_like of bool, shape (n_markers,)
            Observed markers.

        Returns
        -------
        torch.Tensor of float32, shape (embedding_dim,)
            Tissue embedding on the CPU.
        """
        mask = observation_mask(observed, len(sample.marker_names), device=sample.image.device)
        if not mask.any():
            raise ValueError("VirTues acquisition starts with at least one acquired marker.")
        # Unobserved channels are removed, so the encoder never sees their values.
        image = sample.image[mask]
        channel_ids = sample.channel_ids[mask.cpu()].to(self.device)
        h, w = image.shape[-2:]
        if min(h, w) < self.tile_size:
            raise ValueError(f"Tissue {sample.tissue_id} is smaller than tile_size={self.tile_size}.")
        rows = sorted(set(range(0, h - self.tile_size + 1, self.stride)) | {h - self.tile_size})
        cols = sorted(set(range(0, w - self.tile_size + 1, self.stride)) | {w - self.tile_size})
        locations = [(row, col) for row in rows for col in cols]
        cell_ids = torch.unique(sample.cell_mask[sample.cell_mask > 0], sorted=True).cpu()
        if not len(cell_ids):
            raise ValueError(f"Tissue {sample.tissue_id} has no segmented cells.")
        sums = torch.zeros(len(cell_ids), self.embedding_dim, dtype=torch.float32)
        weights = torch.zeros(len(cell_ids), dtype=torch.float32)
        for start in range(0, len(locations), self.batch_size):
            batch_locations = locations[start:start + self.batch_size]
            crops = [image[:, r:r+self.tile_size, c:c+self.tile_size].to(self.device) for r, c in batch_locations]
            with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                output = self.model.encoder.forward_list(crops, [channel_ids] * len(crops), multiplex_mask=None)
            for tokens, (row, col) in zip(output.patch_summary_tokens, batch_locations):
                tokens = tokens.float().cpu()
                segmentation = sample.cell_mask[row:row+self.tile_size, col:col+self.tile_size].cpu()
                for i in range(tokens.shape[0]):
                    for j in range(tokens.shape[1]):
                        patch = segmentation[i*self.patch_size:(i+1)*self.patch_size, j*self.patch_size:(j+1)*self.patch_size]
                        ids, counts = torch.unique(patch[patch > 0], return_counts=True)
                        idx = torch.searchsorted(cell_ids, ids)
                        counts = counts.float()
                        sums[idx] += counts[:, None] * tokens[i, j]
                        weights[idx] += counts
        if not torch.all(weights > 0):
            raise ValueError("The tile grid did not cover every segmented cell.")
        return (sums / weights[:, None]).mean(dim=0)


def load_representation(config):
    """Load the VirTues checkpoint and marker embeddings given in the config."""
    from virtues.modules.multiplex_virtues import MultiplexVirtues
    from virtues.utils.utils import load_marker_embeddings

    checkpoint = Path(config.model.checkpoint)
    embeddings = load_marker_embeddings(config.model.marker_embeddings_dir)
    model = MultiplexVirtues(prior_bias_embeddings=embeddings, **dict(config.model.kwargs))
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file
        weights = load_file(str(checkpoint), device="cpu")
    else:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return VirTuesRepresentation(model, device=config.device, **dict(config.embedding))
