"""Gymnasium environments for feature acquisition on the benchmarks."""

import gymnasium as gym
import numpy as np
import torch
from loguru import logger
from typing import Any, Dict, Optional, Tuple
from abc import ABC
from benchmarks.strategy import MNISTSequencer
from gymnasium import spaces

class BaseRLChg(gym.Env, ABC):
    """Acquire the features of one training or validation point per episode.

    The initial feature is observed at reset, and ``episode_length`` more
    features are acquired. The reward is the decrease in distance to the
    full-view embedding, divided by the distance after the initial feature
    (``reward_type='early_bonus'`` multiplies it by ``rew_strength`` for the
    first ``high_rew_length`` acquisitions).

    In ``eval_mode``, points come from ``X_val`` in the order given by
    ``patient_sampler``; otherwise they are drawn at random from ``X_train``.
    """

    def __init__(self,
                 n_features: int,
                 feature_names: list[str],
                 seed: int,
                 embedding_dim: int,
                 episode_length: int,
                 X_train,
                 X_val,
                 sequencer: MNISTSequencer,
                 eval_mode: bool = False,
                 device: Optional[str] = None,
                 patient_sampler: Optional[Any] = None,
                 initial_feature: Optional[int] = None,
                 reward_type: str = "early_bonus",
                 ep_curr: bool = False,
                 rew_strength: float = 1.5,
                 high_rew_length: Optional[int] = None,
                 **kwargs):
        super().__init__()
        self.n_features = n_features
        self.feature_names = feature_names
        self.seed = seed
        self.embedding_dim = embedding_dim
        self.episode_length = episode_length
        self.X_train = X_train
        self.X_val = X_val
        self.sequencer = sequencer
        self.eval_mode = eval_mode
        self.initial_feature = initial_feature
        self.device = device if device is not None else 'cuda'
        self.ep_curr = ep_curr
        self.action_space= spaces.Discrete(n_features)
        # Training and evaluation episodes start from the same fixed initial feature.
        self.eval_initial_feature = self.initial_feature
        logger.info(f'Initial feature (training and eval): {self.initial_feature}')
        logger.warning(f"Found reward type: {reward_type}")
        self.high_rew_length = high_rew_length
        self.rew_strength = rew_strength
        self.observation_space = spaces.Dict(
            {
                "observed_features": spaces.Box(
                    low=0, high=1, shape=(n_features,), dtype=np.float32
                ),
                "embedding": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(embedding_dim,), dtype=np.float32
                ),
                "step_frac": spaces.Box(
                    low=0.0, high=1.0, shape=(1,), dtype=np.float32
                ),
                "emb_norm": spaces.Box(
                    low=0.0, high=np.inf, shape=(1,), dtype=np.float32
                ),
                "feature_space": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(n_features,), dtype=np.float32
                ),
            }
        )
        self.chosen_feature_mask = np.zeros(n_features, dtype=np.int32)
        self.current_data_point = None
        self.observed_features = []
        self.current_embedding = None
        self.gold_embedding = None
        self.steps_taken = 0
        self.reward_type = reward_type
        self.patient_sampler = patient_sampler

    def reset(self, seed: Optional[int] = None,
              options: Optional[dict] = None) -> Tuple[Dict[str, np.ndarray], Dict]:
        super().reset(seed=seed)
        self.chosen_feature_mask = np.zeros(self.n_features, dtype=np.float32)
        if self.eval_mode:
            next_idx = self.patient_sampler.next()
            self.current_data_point = self.X_val[next_idx].unsqueeze(0)
        else:
            next_idx = np.random.randint(0, self.X_train.shape[0])
            self.current_data_point = self.X_train[next_idx].unsqueeze(0)

        if self.eval_mode:
            initial_feature = self.eval_initial_feature
        else:
            if self.initial_feature is None:
                initial_feature = np.random.randint(0, self.n_features)
            else:
                initial_feature = self.initial_feature

        if self.ep_curr:
            raise NotImplementedError("ep_curr functionality not implemented yet.")

        self.observed_features = [initial_feature]
        self.observed_feature_names = [self.feature_names[initial_feature]]
        self.chosen_feature_mask[initial_feature] = 1.0
        self.current_idx = next_idx

        _, self.gold_embedding = self.sequencer.masked_forward(
            None, False, data=self.current_data_point
        )
        self.current_mask = torch.zeros((1, self.n_features), device=self.device)
        self.current_mask[0, initial_feature] = 1.0
        _, self.current_embedding = self.sequencer.masked_forward(
            self.current_mask, True, data=self.current_data_point
        )
        self.initial_embedding = self.current_embedding.clone()
        self.initial_embedding_distance = torch.norm(self.gold_embedding - self.initial_embedding, p=2).item()
        self.current_embedding_distance = self.initial_embedding_distance
        self.steps_taken = 0
        self.reward = 0.0

        return self._get_observation(), {}

    def _get_observation(self, test_mode=False):
        masked_data_point = self.current_data_point.clone()
        masked_data_point[0, self.chosen_feature_mask == 0] = 0.0
        step_frac = self.steps_taken / self.episode_length
        if test_mode:
            step_frac = min(step_frac, 1.0)

        emb_norm = torch.norm(self.current_embedding, p=2).item() + 1e-8

        return {
            "observed_features": self.chosen_feature_mask,
            "embedding": (self.current_embedding / emb_norm).squeeze(0).cpu().numpy(),
            "step_frac": np.array([step_frac], dtype=np.float32),
            "feature_space": masked_data_point.squeeze(0).cpu().numpy(),
            "emb_norm": np.array([emb_norm], dtype=np.float32),
        }

    def action_masks(self):
        """Return 1 for each feature that has not been acquired."""
        return 1 - self.chosen_feature_mask

    def compute_reward(
        self,
        action: int,
        done: bool,
        prev_reward: float,
        prev_embedding: torch.Tensor,
        prev_embedding_distance: float,
        **kwargs
    ) -> float:
        """Return the reward for the last acquisition and update the current distance."""
        if self.reward_type == "rel_imp":
            self.current_embedding_distance = torch.norm(self.gold_embedding - self.current_embedding, p=2).item()
            reward = (prev_embedding_distance - self.current_embedding_distance) / (self.initial_embedding_distance + 1e-8)
        elif self.reward_type == "early_bonus":
            self.current_embedding_distance = torch.norm(self.gold_embedding - self.current_embedding, p=2).item()
            base_reward = (prev_embedding_distance - self.current_embedding_distance) / (self.initial_embedding_distance + 1e-8)
            if self.steps_taken <= self.high_rew_length:
                base_reward *= self.rew_strength
            reward = base_reward
        elif self.reward_type == "state_quality":
            self.current_embedding_distance = torch.norm(self.gold_embedding - self.current_embedding, p=2).item()
            delta = (prev_embedding_distance - self.current_embedding_distance) / (self.initial_embedding_distance + 1e-8)
            closeness = 1 - (self.current_embedding_distance / (self.initial_embedding_distance + 1e-8))
            reward = delta + closeness * 0.1

        return reward

    def step(self, action: int):
        assert self.chosen_feature_mask[action] == 0, f"Selected feature {action} has already been observed."
        prev_reward = self.reward
        prev_embedding = self.current_embedding.clone()
        prev_embedding_distance = self.current_embedding_distance
        self.chosen_feature_mask[action] = 1
        self.observed_features.append(action)
        self.observed_feature_names.append(self.feature_names[action])

        self.current_mask[0, action] = 1.0

        _, self.current_embedding = self.sequencer.masked_forward(
            self.current_mask, True, data=self.current_data_point
        )
        self.steps_taken += 1
        done = self.steps_taken >= self.episode_length
        self.reward = self.compute_reward(
            action=action,
            done=done,
            prev_reward=prev_reward,
            prev_embedding=prev_embedding,
            prev_embedding_distance=prev_embedding_distance,
        )

        return self._get_observation(), self.reward, done, False, {}


class TestTimeBaseRLChg(BaseRLChg):
    """Acquire every feature of a test point, without reward or termination."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending_test_point = None

    def set_test_point(self, test_point):
        """Set the test point used by the next reset.

        ``VecNormalize`` calls ``reset()`` without arguments, so the point is
        stored here first.

        Parameters
        ----------
        test_point : torch.Tensor, shape (n_features,)
        """
        self.initial_feature = self.eval_initial_feature
        self._pending_test_point = test_point

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Start an episode on the point given to ``set_test_point``."""
        if self._pending_test_point is not None:
            # Skip the base reset, which would sample a different point.
            self.current_data_point = self._pending_test_point.unsqueeze(0)
            self._pending_test_point = None

            self.steps_taken = 0
            self.chosen_feature_mask = np.zeros(self.n_features, dtype=np.float32)

            self.observed_features = [self.eval_initial_feature]
            self.observed_feature_names = [self.feature_names[self.eval_initial_feature]]
            self.chosen_feature_mask[self.eval_initial_feature] = 1.0

            self.current_mask = torch.zeros((1, self.n_features), device=self.device)
            self.current_mask[0, self.eval_initial_feature] = 1.0

            _, self.current_embedding = self.sequencer.masked_forward(
                self.current_mask, True, data=self.current_data_point
            )
            self.reward = 0.0
            return self._get_observation(), {}
        else:
            return super().reset(seed=seed, options=options)

    def _get_observation(self, test_mode=True):
        """Return the observation, with the step fraction capped at 1."""
        return super()._get_observation(test_mode=True)

    def step(self, action: int):
        """Acquire a feature; the reward is 0 and the episode never ends."""
        assert self.chosen_feature_mask[action] == 0, f"Selected feature {action} has already been observed."

        self.chosen_feature_mask[action] = 1.0
        self.observed_features.append(action)
        self.observed_feature_names.append(self.feature_names[action])
        self.steps_taken += 1

        self.current_mask[0, action] = 1.0

        _, self.current_embedding = self.sequencer.masked_forward(
            self.current_mask, True, data=self.current_data_point
        )

        # The rollout loop stops after all features are acquired.
        return self._get_observation(), 0.0, False, False, {}
