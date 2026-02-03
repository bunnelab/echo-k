"""Embeddings from a frozen benchmark masked autoencoder."""

import torch

from common.representations import FrozenRepresentation


class MaskedAutoencoderRepresentation(FrozenRepresentation):
    """Embeddings from a frozen masked autoencoder.

    Inputs are normalized as during backbone training: MiniBooNE features
    are z-scored with training-split statistics, image features are not.

    Parameters
    ----------
    model : torch.nn.Module
        Autoencoder with an ``encoder(sample, mask)`` method.
    feature_mean, feature_std : torch.Tensor, optional
        Training-split mean and standard deviation. Give both or neither.
    """

    def __init__(self, model, feature_mean=None, feature_std=None):
        if (feature_mean is None) != (feature_std is None):
            raise ValueError("Both normalization statistics must be supplied together.")
        self.model = model.eval().requires_grad_(False)
        self.feature_mean = feature_mean
        self.feature_std = feature_std

    @torch.no_grad()
    def embed(self, sample):
        """Return the full-view embeddings of a batch."""
        return self.partial_embed(sample, torch.ones_like(sample))

    @torch.no_grad()
    def partial_embed(self, sample, observed):
        """Return the embeddings of a batch from its observed features.

        Parameters
        ----------
        sample : torch.Tensor, shape (batch_size, n_features)
            Unnormalized feature values.
        observed : array_like
            Binary mask of shape ``(n_features,)`` or ``sample.shape``.

        Returns
        -------
        torch.Tensor, shape (batch_size, latent_dim)
        """
        mask = torch.as_tensor(observed, dtype=sample.dtype, device=sample.device)
        if mask.shape == sample.shape[-1:]:
            mask = mask.expand_as(sample)
        if mask.shape != sample.shape or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Expected a binary mask matching the sample feature dimensions.")
        if self.feature_mean is not None:
            sample = (sample - self.feature_mean) / self.feature_std
        return self.model.encoder(sample, mask)
