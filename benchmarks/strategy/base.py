"""Acquisition state and probe outputs for one test point at a time."""

import torch
from typing import Tuple, Optional
from benchmarks.representation import MaskedAutoencoderRepresentation


class MNISTSequencer():
    """Acquire the features of one test point at a time.

    Subclasses choose the next feature in :meth:`query`. After every
    acquisition the embedding and the probe's logits are recorded; the probe
    is only used for evaluation. Used for all three benchmark datasets.
    """

    def __init__(
        self,
        encoder,
        probe,
        n_features: int,
        feature_names: list[str],
        seed: int,
        all_data: torch.Tensor,
        all_labels: torch.Tensor,
        dataset_name: str,
        num_classes: Optional[int] = None,
        first_feature_index: int = 0,
        device: Optional[str] = None,
        **kwargs
    ):
        self.n_features = n_features
        self.feature_names = feature_names
        self.seed = seed
        self.all_data = all_data
        self.all_labels = all_labels
        self.dataset_name = dataset_name
        self.num_classes = num_classes
        self.first_feature_index = first_feature_index
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.encoder = encoder.to(device)
        self.probe = probe.to(device)

        self.encoder.eval()
        self.probe.eval()

        # Use the same train-split z-scoring as backbone training.
        if self.dataset_name == 'miniboone':
            self.feature_mean = kwargs['X_train'].mean(dim=0, keepdim=True).to(self.device)
            self.feature_std = kwargs['X_train'].std(dim=0, keepdim=True).clamp_min(1e-6).to(self.device)
        else:
            self.feature_mean = None
            self.feature_std = None
        self.representation = MaskedAutoencoderRepresentation(
            self.encoder, self.feature_mean, self.feature_std
        )

    def _update_mask(self, new_feature_index: int) -> None:
        """Mark a feature as observed in the current mask."""
        self.current_mask[0, new_feature_index] = 1.0

    def masked_forward(
        self,
        custom_mask: torch.Tensor | None = None,
        use_mask: bool = True,
        data=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the probe logits and embeddings of a batch.

        Parameters
        ----------
        custom_mask : torch.Tensor, optional
            Feature mask. Defaults to the current point's acquired features.
        use_mask : bool, optional
            If False, all features are observed.
        data : torch.Tensor, optional
            Feature batch. Defaults to the current point.

        Returns
        -------
        logits : torch.Tensor, shape (batch_size, num_classes)
        embeddings : torch.Tensor, shape (batch_size, latent_dim)
        """
        with torch.no_grad():
            if use_mask:
                if custom_mask is not None:
                    mask_to_use = custom_mask
                else:
                    mask_to_use = self.current_mask
            else:
                mask_to_use = None

            if data is None:
                data = self.current_data_point.to(self.device)
            else:
                data = data.to(self.device)
            if mask_to_use is not None:
                mask_to_use = mask_to_use.to(self.device)
            else:
                mask_to_use = torch.ones_like(data)

            embeddings = self.representation.partial_embed(data, mask_to_use)

            logits = self.probe(embeddings)

        return logits, embeddings

    def start_new_data_point(self, point_idx: int) -> None:
        """Start a new test point and acquire its initial feature."""
        self.current_index = point_idx
        self.current_data_point = self.all_data[point_idx].unsqueeze(0)
        self.current_true_label = self.all_labels[point_idx]
        self.observed_features = []
        self.model_embeddings = []
        self.model_logits = []
        self.model_predictions = []
        _, self.current_gold_embedding = self.masked_forward(None, use_mask=False)
        self.current_mask = torch.zeros((1, self.n_features))
        self.post_query(self.first_feature_index)

    def post_query(self, new_feature_index: int) -> None:
        """Acquire a feature and record the new embedding and probe outputs."""
        self.observed_features.append(new_feature_index)
        self._update_mask(new_feature_index)
        logits, embeddings = self.masked_forward()
        self.model_logits.append(logits.detach().cpu())
        self.model_embeddings.append(embeddings.detach().cpu())
        self.model_predictions.append(torch.argmax(logits, dim=1).detach().cpu().squeeze())

    def return_current_state(self):
        """Return the acquisition order and the outputs after each acquisition."""
        return {
            "observed_features": self.observed_features,
            "model_logits": torch.cat(self.model_logits, dim=0),
            "model_embeddings": torch.cat(self.model_embeddings, dim=0),
            "model_predictions": torch.tensor(self.model_predictions),
            "current_true_label": self.current_true_label,
            "current_data_point": self.current_data_point,
            "current_index": self.current_index,
        }

    def end_current_data_point(self) -> None:
        """Clean up after a test point; subclasses may override this."""

    def query(self) -> int:
        """Return the index of the next feature to acquire."""
        raise NotImplementedError
