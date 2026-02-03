"""Validation and checkpoint selection during PPO training."""

import os
from typing import List, Optional, Tuple

import numpy as np
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import sync_envs_normalization


class FixedEvalSampler:
    """Cycle through a fixed list of validation indices."""

    def __init__(self, indices):
        self.indices = list(indices)
        self.pos = 0

    def next(self):
        """Return the next index, starting over after the last one."""
        idx = self.indices[self.pos]
        self.pos = (self.pos + 1) % len(self.indices)
        return idx


class TopKMaskableEvalCallback(MaskableEvalCallback):
    """Keep the ``top_k`` checkpoints with the highest mean validation reward.

    Checkpoints are saved as ``<save_prefix>_step-<step>_reward-<reward>.zip``
    in ``best_model_save_path``. The best one is also saved as
    ``best_model.zip``.

    Parameters
    ----------
    *args, **kwargs
        Passed to ``MaskableEvalCallback``.
    top_k : int, optional
        Number of checkpoints to keep.
    save_vecnormalize : bool, optional
        Also save the ``VecNormalize`` statistics with each checkpoint.
    save_prefix : str, optional
        Filename prefix of the checkpoints.
    """

    def __init__(self, *args,
                 top_k: int = 5,
                 save_vecnormalize: bool = True,
                 save_prefix: str = "eval",
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.top_k = int(top_k)
        self.save_vecnormalize = bool(save_vecnormalize)
        self.save_prefix = str(save_prefix)
        # Entries are (mean_reward, step, model_path, vecnormalize_path or None).
        self._topk: List[Tuple[float, int, str, Optional[str]]] = []

    def _save_vecnormalize(self, path):
        """Save the normalization statistics in evaluation mode; return the path or None."""
        vec = self.model.get_vec_normalize_env()
        if vec is None:
            return None
        was_training = vec.training
        vec.training = False
        vec.save(path)
        vec.training = was_training
        return path

    def _save_snapshot(self, mean_reward: float) -> Tuple[str, Optional[str]]:
        base = os.path.join(self.best_model_save_path, f"{self.save_prefix}_step-{self.num_timesteps}_reward-{mean_reward:.6f}")
        self.model.save(f"{base}.zip")
        vec_path = self._save_vecnormalize(f"{base}_vecnormalize.pkl") if self.save_vecnormalize else None
        return f"{base}.zip", vec_path

    def _threshold(self) -> float:
        """Return the lowest reward that still earns a place in the top k."""
        if len(self._topk) < self.top_k:
            return -np.inf
        return min(entry[0] for entry in self._topk)

    def _prune_extra(self) -> None:
        """Delete the lowest-reward checkpoints beyond ``top_k``."""
        self._topk.sort(key=lambda x: (x[0], x[1]), reverse=True)
        while len(self._topk) > self.top_k:
            _, _, model_path, vec_path = self._topk.pop()
            os.remove(model_path)
            if vec_path:
                os.remove(vec_path)

    def _init_callback(self) -> None:
        super()._init_callback()
        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)

    def _on_step(self) -> bool:
        cont = True
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if self.model.get_vec_normalize_env() is not None:
                sync_envs_normalization(self.training_env, self.eval_env)

            self._is_success_buffer = []
            ep_rewards, ep_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=self._log_success_callback,
                use_masking=self.use_masking,
            )
            mean_reward = float(np.mean(ep_rewards))
            self.last_mean_reward = mean_reward

            self.logger.record("eval/mean_reward", mean_reward)
            self.logger.record("eval/mean_ep_length", float(np.mean(ep_lengths)))
            self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
            self.logger.dump(self.num_timesteps)

            if mean_reward > self.best_mean_reward:
                if self.verbose > 0:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                    if self.save_vecnormalize:
                        self._save_vecnormalize(os.path.join(self.best_model_save_path, "best_model_vecnormalize.pkl"))
                self.best_mean_reward = mean_reward
                if self.callback_on_new_best is not None:
                    cont = self.callback_on_new_best.on_step()

            if self.best_model_save_path is not None and self.top_k > 0 and mean_reward >= self._threshold():
                model_path, vec_path = self._save_snapshot(mean_reward)
                self._topk.append((mean_reward, int(self.num_timesteps), model_path, vec_path))
                self._prune_extra()

            if self.callback is not None:
                cont = cont and self._on_event()

        return cont
