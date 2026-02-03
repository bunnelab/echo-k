"""Gymnasium environment for marker acquisition with a frozen VirTues backbone."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch


class MarkerAcquisitionEnv(gym.Env):
    """Acquire the markers of one tissue per episode.

    The initial marker is observed at reset. Each step acquires one more
    marker, and the reward is the decrease in distance to the full-view
    embedding, divided by the distance after the initial marker.

    Parameters
    ----------
    dataset : NSCLCTissues
        Tissues of one split.
    representation : VirTuesRepresentation
        Frozen backbone.
    initial_marker : str
        Marker observed at reset.
    episode_length : int
        Acquisitions per training episode, not counting the initial marker.
    rew_strength : float, optional
        Reward multiplier for the first ``high_rew_length`` acquisitions.
    high_rew_length : int, optional
        Number of acquisitions that receive ``rew_strength``.
    eval_mode : bool, optional
        Cycle through ``n_eval_points`` fixed tissues instead of sampling.
    rollout : bool, optional
        Acquire the whole panel without computing the full-view embedding
        or reward.
    n_eval_points : int, optional
        Number of evenly spaced tissues used in ``eval_mode``.
    """

    def __init__(self, dataset, representation, *, initial_marker, episode_length,
                 rew_strength=1.5, high_rew_length=5, eval_mode=False,
                 rollout=False, n_eval_points=100):
        self.dataset, self.representation = dataset, representation
        self.n_features = len(dataset.markers)
        if not 1 <= episode_length < self.n_features:
            raise ValueError("episode_length must be between 1 and the panel size minus 1.")
        if high_rew_length < 0 or n_eval_points < 1:
            raise ValueError("Require a nonnegative reward threshold and at least one validation point.")
        self.initial_feature = dataset.markers.index(initial_marker)
        self.episode_length = int(episode_length)
        self.rew_strength, self.high_rew_length = float(rew_strength), int(high_rew_length)
        self.eval_mode, self.rollout = eval_mode, rollout
        self.eval_indices = np.linspace(0, len(dataset)-1, min(n_eval_points, len(dataset)), dtype=np.int64)
        self.eval_position = 0
        self.action_space = spaces.Discrete(self.n_features)
        self.observation_space = spaces.Dict({
            "observed_features": spaces.Box(0, 1, (self.n_features,), np.float32),
            "embedding": spaces.Box(-np.inf, np.inf, (representation.embedding_dim,), np.float32),
            "emb_norm": spaces.Box(0, np.inf, (1,), np.float32),
            "step_frac": spaces.Box(0, 1, (1,), np.float32),
            "feature_space": spaces.Box(-np.inf, np.inf, (self.n_features,), np.float32),
        })

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and "index" in options:
            index = int(options["index"])
        elif self.eval_mode:
            index = int(self.eval_indices[self.eval_position])
            self.eval_position = (self.eval_position + 1) % len(self.eval_indices)
        else:
            index = int(self.np_random.integers(len(self.dataset)))
        self.sample = self.dataset[index]
        self.mask = torch.zeros(self.n_features, dtype=torch.bool)
        self.mask[self.initial_feature] = True
        self.order = [self.initial_feature]
        self.steps_taken = 0
        self.current_embedding = self.representation.partial_embed(self.sample, self.mask).detach().float().cpu()
        if not self.rollout:
            self.gold_embedding = self.representation.embed(self.sample).detach().float().cpu()
            self.distance = torch.linalg.vector_norm(self.gold_embedding - self.current_embedding).item()
            self.initial_distance = self.distance
        return self._observation(), {}

    def _observation(self):
        norm = self.current_embedding.norm().item() + 1e-8
        # Mean intensity of each acquired marker; zero for the others.
        values = np.zeros(self.n_features, dtype=np.float32)
        values[self.mask.numpy()] = self.sample.image[self.mask].mean(dim=(-2, -1)).cpu().numpy()
        return {
            "observed_features": self.mask.numpy().astype(np.float32),
            "embedding": (self.current_embedding / norm).numpy(),
            "emb_norm": np.array([norm], dtype=np.float32),
            "step_frac": np.array([min(self.steps_taken / self.episode_length, 1.0)], dtype=np.float32),
            "feature_space": values,
        }

    def action_masks(self):
        """Return True for each marker that has not been acquired."""
        return (~self.mask).numpy()

    def step(self, action):
        action = int(action)
        # A negative index would acquire a marker but record the wrong one.
        if not self.action_space.contains(action) or self.mask[action]:
            raise ValueError(f"Marker {action} is unavailable or already acquired.")
        limit = self.n_features - 1 if self.rollout else self.episode_length
        if self.steps_taken >= limit:
            raise RuntimeError("Episode has ended; call reset before acquiring another marker.")
        self.mask[action] = True
        self.order.append(action)
        self.steps_taken += 1
        self.current_embedding = self.representation.partial_embed(self.sample, self.mask).detach().float().cpu()
        reward = 0.0
        if not self.rollout:
            distance = torch.linalg.vector_norm(self.gold_embedding - self.current_embedding).item()
            reward = (self.distance - distance) / (self.initial_distance + 1e-8)
            if self.steps_taken <= self.high_rew_length:
                reward *= self.rew_strength
            self.distance = distance
        return self._observation(), reward, self.steps_taken >= limit, False, {}
