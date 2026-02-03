"""Reading run configurations and finding checkpoints for rollouts."""

import os
from pathlib import Path
from typing import Dict, List, Tuple

from loguru import logger
import re

from omegaconf import OmegaConf


def saved_run_config(run_path):
    """Return the run settings from ``config.yaml``, or None if there is none."""
    path = Path(run_path) / "config.yaml"
    if not path.is_file():
        return None  # Older runs only encode these fields in their path.
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    return {key: config[key] for key in ("env_name", "dataset_name", "seed", "episode_length")}


def select_checkpoint_pair(checkpoint_dir, step):
    """Return the model and ``VecNormalize`` files of the checkpoint at ``step``.

    Parameters
    ----------
    checkpoint_dir : str or pathlib.Path
        ``<run_dir>/checkpoints/best_model``.
    step : int
        Training step.

    Returns
    -------
    model_path, vecnorm_path : str
    """
    directory = Path(checkpoint_dir)
    pattern = re.compile(r".+_step-(\d+)_reward-(-?\d+(?:\.\d+)?)\.zip")
    matches = []
    for path in directory.glob("*.zip"):
        match = pattern.fullmatch(path.name)
        if match and int(match.group(1)) == int(step):
            matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected one checkpoint for step {step} in {directory}; found {matches}")
    model_path = matches[0]
    vec_path = model_path.with_name(model_path.stem + "_vecnormalize.pkl")
    return str(model_path), str(vec_path)


def parse_run_path(run_path: str, env_names=("base_rl_chg",)) -> Dict:
    """Return the environment, dataset, seed and episode length of a run.

    They are read from ``config.yaml``. Older runs without it are parsed
    from the directory name, which contains the environment name, then the
    dataset, ``seed_<seed>`` and ``EL_<episode_length>``.

    Parameters
    ----------
    run_path : str
        Training run directory.
    env_names : iterable of str, optional
        Environment names to look for in the path.

    Returns
    -------
    dict
    """
    saved = saved_run_config(run_path)
    if saved is not None:
        return saved

    run_path = run_path.rstrip('/')
    parts = run_path.split('/')

    config = {}

    if len(parts) < 5:
        raise ValueError(f"Invalid run_path structure: {run_path}")

    env_idx = None
    for i, part in enumerate(parts):
        if part in env_names:
            env_idx = i
            break

    if env_idx is None:
        raise ValueError(f"Could not find valid env_name in path: {run_path}")

    config['env_name'] = parts[env_idx]
    config['dataset_name'] = parts[env_idx + 1]

    seed_part = [p for p in parts if p.startswith('seed_')]
    if seed_part:
        config['seed'] = int(seed_part[0].split('_')[1])
    else:
        config['seed'] = 0

    el_part = [p for p in parts if p.startswith('EL_')]
    if el_part:
        try:
            config['episode_length'] = int(el_part[0].split('_')[1])
        except Exception:
            config['episode_length'] = el_part[0].split('_')[1]  # could be 'random'
    else:
        raise ValueError(f"Could not find episode length (EL_) in path: {run_path}")

    return config


def extract_checkpoint_info(filename: str) -> Tuple[int, float]:
    """Return the step and reward in a filename like ``..._step-2048_reward-0.5...``."""
    step_match = re.search(r'step-(\d+)', filename)
    if not step_match:
        raise ValueError(f"Could not extract step number from {filename}")
    step = int(step_match.group(1))

    reward_match = re.search(r'reward-(-?\d+\.?\d*)', filename)
    if not reward_match:
        raise ValueError(f"Could not extract reward from {filename}")
    reward = float(reward_match.group(1))

    return step, reward


def find_best_checkpoints(run_path: str, top_k: int = 5) -> List[Tuple[int, float]]:
    """Return the ``top_k`` checkpoints of a run with the highest validation reward.

    Returns
    -------
    list of tuple of (int, float)
        ``(step, reward)``, highest reward first.
    """
    logger.info(f"Finding best checkpoints in {run_path}...")
    ckpt_dir = f'{run_path}/checkpoints/best_model'
    all_files = os.listdir(ckpt_dir)
    vecnorm_files = [f for f in all_files if f.endswith('_vecnormalize.pkl')]

    checkpoint_info = []
    for filename in vecnorm_files:
        try:
            step, reward = extract_checkpoint_info(filename)
            checkpoint_info.append((step, reward))
        except ValueError as e:
            logger.warning(f"Skipping file {filename}: {e}")
            continue

    if not checkpoint_info:
        raise ValueError(f"Could not parse any valid checkpoints from {ckpt_dir}")

    checkpoint_info.sort(key=lambda x: x[1], reverse=True)
    top_checkpoints = checkpoint_info[:top_k]

    logger.info(f"Found {len(checkpoint_info)} checkpoints. Top {len(top_checkpoints)} by reward:")
    for step, reward in top_checkpoints:
        logger.info(f"  Step {step}: Reward = {reward:.6f}")

    return top_checkpoints
