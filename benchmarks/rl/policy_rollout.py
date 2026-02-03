"""Roll out one benchmark checkpoint on the test set.

Shared by the serial (``rollout.py``) and parallel (``parallel_rollout.py``)
entry points.
"""

import os
import pickle
from typing import Dict

import numpy as np
from loguru import logger
from tqdm import tqdm
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib.ppo_mask import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks

from benchmarks.rl.base import TestTimeBaseRLChg
from benchmarks.strategy import MNISTSequencer
from benchmarks.utils import set_seed, load_dataset
from benchmarks.model_loading import load_model_instances, first_feature_map
from benchmarks.rl.checkpoints import parse_run_path, select_checkpoint_pair

env_map = {
    'base_rl_chg': TestTimeBaseRLChg,
}


@logger.catch(reraise=True)
def perform_rollout(
    run_path: str,
    ckpt_num: int,
    env_kwargs: Dict = None,
    force_rerun: bool = False
) -> str:
    """Acquire all features of every test point with one checkpoint.

    Parameters
    ----------
    run_path : str
        Training run directory.
    ckpt_num : int
        Training step of the checkpoint.
    env_kwargs : dict, optional
        Extra environment arguments.
    force_rerun : bool, optional
        Recompute the rollout if it already exists.

    Returns
    -------
    str
        ``<run_path>/rollouts/rollout_ckpt_<ckpt_num>.pkl``, a dict from
        test-point index to feature order.
    """
    config = parse_run_path(run_path, env_names=env_map)
    logger.info(f"Parsed config from run_path: {config}")

    env_kwargs = env_kwargs or {}
    env_name = config['env_name']
    dataset_name = config['dataset_name']
    seed = config['seed']
    episode_length = config['episode_length']

    env_class = env_map[env_name]

    set_seed(seed)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), num_classes = load_dataset(dataset_name)
    n_features = X_train.shape[1]

    rollout_dir = f'{run_path}/rollouts'
    os.makedirs(rollout_dir, exist_ok=True)
    rollout_path = f'{rollout_dir}/rollout_ckpt_{ckpt_num}.pkl'

    if os.path.exists(rollout_path) and not force_rerun:
        logger.info(f"Rollout already exists at {rollout_path}")
        return rollout_path

    seed_str = f'seed_{seed}'
    model, probe, model_conf = load_model_instances(dataset_name, seed_str, X_train, y_train, num_classes)

    method_kwargs = {'X_val': X_val, 'y_val': y_val, 'X_train': X_train, 'y_train': y_train}
    sequencer = MNISTSequencer(
        encoder=model,
        probe=probe,
        n_features=n_features,
        feature_names=[f"pixel_{i}" for i in range(n_features)],
        seed=seed,
        all_data=X_test,
        all_labels=y_test,
        dataset_name=dataset_name,
        num_classes=num_classes,
        **method_kwargs,
    )

    ckpt_path = f'{run_path}/checkpoints/best_model/'
    model_path, vecnorm_path = select_checkpoint_pair(ckpt_path, ckpt_num)

    logger.info(f"Loading model from {model_path}")
    logger.info(f"Loading vecnorm from {vecnorm_path}")

    def _make_env(rank: int = 0):
        def _init():
            env = env_class(
                n_features=n_features,
                feature_names=sequencer.feature_names,
                seed=seed,
                embedding_dim=model_conf.latent_dim,
                episode_length=episode_length,
                X_train=X_train,
                X_val=X_val,
                sequencer=sequencer,
                eval_mode=True,
                patient_sampler=None,
                initial_feature=first_feature_map[dataset_name],
                **env_kwargs
            )
            return env
        return _init

    ppo_model = MaskablePPO.load(model_path)
    env = DummyVecEnv([_make_env()])
    rl_env = VecNormalize.load(vecnorm_path, env)
    rl_env.training = False
    rl_env.norm_reward = False
    rl_env.norm_obs = False

    test_feature_selection_dict = {}

    def perform_query(rl_env, ppo_model, obs):
        current_am = get_action_masks(rl_env)
        action, _ = ppo_model.predict(obs, action_masks=current_am, deterministic=True)
        obs, _, _, _ = rl_env.step(action)
        if isinstance(action, np.ndarray):
            action = action[0]
        return action, obs

    logger.info(f"Starting rollout for checkpoint {ckpt_num} with {len(X_test)} samples.")

    for idx in tqdm(range(X_test.shape[0])):
        sample = X_test[idx]
        observed_features = [first_feature_map[dataset_name]]

        for i in range(rl_env.num_envs):
            rl_env.envs[i].set_test_point(test_point=sample)

        obs = rl_env.reset()
        for _ in range(n_features - 1):
            new_feature, obs = perform_query(rl_env, ppo_model, obs)
            observed_features.append(new_feature)

        test_feature_selection_dict[idx] = observed_features

    with open(rollout_path, 'wb') as f:
        pickle.dump(test_feature_selection_dict, f)

    logger.info(f"Saved rollout to {rollout_path}")
    return rollout_path
