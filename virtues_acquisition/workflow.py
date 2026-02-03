"""Embedding, policy training and rollout for VirTues marker acquisition."""

from pathlib import Path
import random

import numpy as np
import torch
from tqdm import tqdm
from omegaconf import OmegaConf

from .config import policy_contract, save_config
from .env import MarkerAcquisitionEnv


def seed_everything(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_env(config, dataset, representation, **kwargs):
    """Build the acquisition environment for one split."""
    return MarkerAcquisitionEnv(
        dataset, representation, initial_marker=config.initial_marker,
        episode_length=config.episode_length,
        rew_strength=config.reward.rew_strength,
        high_rew_length=config.reward.high_rew_length,
        n_eval_points=config.n_eval_points, **kwargs,
    )


def train(config, datasets, representation):
    """Train a PPO policy and keep the five checkpoints with the highest validation reward."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sb3_contrib import MaskablePPO
    from common.rl_callbacks import TopKMaskableEvalCallback

    root = Path(config.run_dir)
    checkpoint_dir = root / "checkpoints/best_model"
    # Checkpoints from an earlier run would be ranked together with the new ones.
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise FileExistsError(f"Run already contains checkpoints: {root}. Choose another run_dir.")
    save_config(config, root)
    train_env = DummyVecEnv([lambda: Monitor(make_env(config, datasets["train"], representation))])
    val_env = DummyVecEnv([lambda: Monitor(make_env(config, datasets["val"], representation, eval_mode=True))])
    kwargs = OmegaConf.to_container(config.rl_kwargs, resolve=True)
    kwargs.setdefault("verbose", 1)
    policy = MaskablePPO("MultiInputPolicy", train_env, seed=config.seed, device=config.device, **kwargs)
    # Saved with every checkpoint so that rollout can check it against its config.
    policy.acquisition_contract = policy_contract(config)
    callback = TopKMaskableEvalCallback(
        val_env, best_model_save_path=str(checkpoint_dir),
        n_eval_episodes=min(config.n_eval_points, len(datasets["val"])),
        eval_freq=min(2048, policy.n_steps), deterministic=True, use_masking=True,
        top_k=5, save_vecnormalize=False, save_prefix="eval_model",
    )
    try:
        policy.learn(total_timesteps=config.total_timesteps, callback=callback)
        policy.save(root / "final_model")
    finally:
        train_env.close()
        val_env.close()


def embed(config, dataset, representation):
    """Embed every tissue in a split from all markers or from ``config.observed_markers``.

    Returns
    -------
    pathlib.Path
        ``<run_dir>/embeddings/<split>.pt``.
    """
    mask = None
    if config.observed_markers is not None:
        selected = list(config.observed_markers)
        unknown = set(selected) - set(dataset.markers)
        if unknown:
            raise ValueError(f"observed_markers not in the panel: {sorted(unknown)}")
        mask = torch.tensor([marker in selected for marker in dataset.markers])
    embeddings = []
    for sample in tqdm(dataset, desc=f"Embedding {config.split}"):
        z = representation.embed(sample) if mask is None else representation.partial_embed(sample, mask)
        embeddings.append(z.detach().cpu())
    root = Path(config.run_dir) / "embeddings"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{config.split}.pt"
    torch.save({"tissue_ids": dataset.tissue_ids, "embeddings": torch.stack(embeddings),
                "markers": dataset.markers,
                "observed_markers": None if config.observed_markers is None else list(config.observed_markers)}, path)
    save_config(config, root, f"{config.split}.yaml")
    return path


def acquire(config, datasets, representation):
    """Roll out the policy on every tissue in a split until all markers are acquired.

    Returns
    -------
    pathlib.Path
        ``<run_dir>/rollouts/ppo_<split>.pt``, with the acquisition order and
        the embedding after each acquisition for every tissue.
    """
    from sb3_contrib import MaskablePPO

    dataset = datasets[config.split]
    env = make_env(config, dataset, representation, rollout=True)
    try:
        checkpoint = config.policy_checkpoint or str(Path(config.run_dir) / "checkpoints/best_model/best_model.zip")
        policy = MaskablePPO.load(checkpoint, env=env, device=config.device)
        if getattr(policy, "acquisition_contract", None) != policy_contract(config):
            raise ValueError("Selected policy configuration differs from training (panel, preprocessing or backbone).")
        results = {}
        for index in tqdm(range(len(dataset)), desc=f"ppo: {config.split}"):
            obs, _ = env.reset(options={"index": index})
            embeddings = [env.current_embedding.clone()]
            for _ in range(env.n_features - 1):
                action, _ = policy.predict(obs, deterministic=True, action_masks=env.action_masks())
                obs, _, _, _, _ = env.step(int(np.asarray(action).item()))
                embeddings.append(env.current_embedding.clone())
            results[env.sample.tissue_id] = {"order": env.order.copy(), "embeddings": torch.stack(embeddings)}
        root = Path(config.run_dir) / "rollouts"
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"ppo_{config.split}.pt"
        torch.save({"markers": dataset.markers, "method": "ppo", "tissues": results}, path)
        save_config(config, root, f"ppo_{config.split}.yaml")
        return path
    finally:
        env.close()
