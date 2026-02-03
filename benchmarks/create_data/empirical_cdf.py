"""The empirical-CDF Gaussian transform used to prepare MiniBooNE."""

import torch


class EmpiricalCDF:
    """Map empirical feature CDFs to standard-normal scores.

    Parameters
    ----------
    num_bins : int, optional
        Number of points in each quantile and value grid.
    size_normal : float, optional
        Standard deviation of Gaussian jitter added during fitting.
    ratio_uniform : float, optional
        Number of uniform augmentation rows as a fraction of input rows.

    Notes
    -----
    Fit on fully observed float32 CPU training tensors. Reuse the fitted
    grids for validation and test data.
    """

    def __init__(self, num_bins=200, size_normal=1e-5, ratio_uniform=0.05):
        self.num_bins = num_bins
        self.size_normal = size_normal
        self.ratio_uniform = ratio_uniform

    @torch.no_grad()
    def fit(self, x):
        """Fit per-feature grids using Gaussian jitter and uniform augmentation."""
        if x.ndim != 2 or x.shape[0] < self.num_bins:
            raise ValueError("CDF fitting requires a matrix with at least num_bins training rows.")
        # Preserve this order: Gaussian jitter, then uniform augmentation.
        x = x + self.size_normal * torch.randn_like(x)
        minimum = torch.min(x, dim=0)[0]
        maximum = torch.max(x, dim=0)[0]
        uniform = (maximum - minimum) * torch.rand(
            size=(int(self.ratio_uniform * x.shape[0]), x.shape[-1])
        ) + minimum
        x = torch.sort(torch.cat([x, uniform], dim=0), dim=0)[0]
        n_samples, n_features = x.shape
        step = int(n_samples / self.num_bins)

        self.values = torch.empty((n_features, self.num_bins))
        self.values[:, 0], self.values[:, -1] = x[0, :], x[-1, :]
        self.cdf = torch.empty((n_features, self.num_bins))
        self.cdf[:, 0] = 1 / (n_samples + 1)
        self.cdf[:, -1] = n_samples / (n_samples + 1)
        for index in range(1, self.num_bins - 1):
            self.values[:, index] = x[step * index, :]
            self.cdf[:, index] = step * index / n_samples

        # Merge equally spaced quantiles with an equally spaced value grid.
        increments = ((x[-1, :] - x[0, :]) / (self.num_bins - 1.0)).unsqueeze(-1)
        grid = x[0, :].unsqueeze(-1) + increments * torch.arange(self.num_bins).unsqueeze(0)
        indices = torch.searchsorted(x.T.contiguous(), grid.contiguous(), right=True)
        grid_cdf = indices / n_samples
        grid_values = torch.gather(x.T, dim=-1, index=indices.clamp(min=0, max=n_samples - 1))
        grid_values[:, 0], grid_values[:, -1] = x[0, :], x[-1, :]
        grid_cdf[:, 0] = 1 / (n_samples + 1)
        grid_cdf[:, -1] = n_samples / (n_samples + 1)
        self.values = torch.sort(torch.cat([self.values, grid_values], dim=-1), dim=-1)[0][:, 1:-1]
        self.cdf = torch.sort(torch.cat([self.cdf, grid_cdf], dim=-1), dim=-1)[0][:, 1:-1]

        slopes = (self.cdf[:, 1:] - self.cdf[:, :-1]) / (self.values[:, 1:] - self.values[:, :-1])
        self.slopes = torch.cat([torch.zeros(n_features, 1), slopes, torch.zeros(n_features, 1)], dim=-1)

    @torch.no_grad()
    def transform(self, x):
        """Interpolate fitted CDFs and return standard-normal feature scores."""
        indices = torch.searchsorted(self.values.contiguous(), x.T.contiguous(), right=True)
        slopes = torch.gather(self.slopes, dim=-1, index=indices).T
        left = (indices - 1).clamp(min=0, max=self.cdf.shape[-1] - 1)
        cdf = torch.gather(self.cdf, dim=-1, index=left).T
        values = torch.gather(self.values, dim=-1, index=left).T
        probabilities = torch.clamp(slopes * (x - values) + cdf, min=1e-7, max=1.0 - 1e-7)
        return 2**0.5 * torch.erfinv(2 * probabilities - 1)
