"""Interface for full-view and partial embeddings of a frozen backbone."""

from abc import ABC, abstractmethod

import torch


class FrozenRepresentation(ABC):
    """Embeddings from a frozen backbone.

    A partial embedding may only depend on the values of observed features.
    """

    @abstractmethod
    def embed(self, sample) -> torch.Tensor:
        """Return the full-view embedding of a sample."""

    @abstractmethod
    def partial_embed(self, sample, observed: torch.Tensor) -> torch.Tensor:
        """Return the embedding of a sample from its observed features.

        Parameters
        ----------
        sample : object
            Sample in the format the backbone expects.
        observed : torch.Tensor
            Binary mask, 1 for observed features.

        Returns
        -------
        torch.Tensor
            Embedding in the same space as :meth:`embed`.
        """


def observation_mask(observed, n_features, *, device=None):
    """Convert a 0/1 or boolean mask to a boolean tensor.

    Parameters
    ----------
    observed : array_like, shape (n_features,)
        Mask values.
    n_features : int
        Number of features.
    device : str or torch.device, optional
        Device of the returned mask.

    Returns
    -------
    torch.Tensor of bool, shape (n_features,)
    """
    mask = torch.as_tensor(observed, device=device)
    if mask.ndim != 1 or mask.numel() != n_features:
        raise ValueError(f"Expected a binary mask of shape ({n_features},).")
    # Values such as 2 would otherwise silently count as observed.
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("Acquisition masks must contain only 0/1 or booleans.")
    return mask.bool()
