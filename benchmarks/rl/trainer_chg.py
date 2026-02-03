"""Train an ECHO-k policy with PPO on a benchmark dataset."""

import os
import gymnasium as gym
import datetime
from typing import Callable, List, Optional

import numpy as np
from loguru import logger
from stable_baselines3.common.callbacks import CallbackList, ProgressBarCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from sb3_contrib.common.maskable.policies import MaskableMultiInputActorCriticPolicy
from sb3_contrib.ppo_mask import MaskablePPO
from omegaconf import OmegaConf
from benchmarks.utils import load_dataset, set_seed
from benchmarks.rl.base import BaseRLChg
from benchmarks.strategy import MNISTSequencer
from benchmarks.model_loading import load_model_instances, first_feature_map


from common.rl_callbacks import FixedEvalSampler, TopKMaskableEvalCallback


def _make_env(rank: int, is_eval: bool=False, fixed_eval_indices: Optional[List[int]]=None) -> Callable[[], gym.Env]:
    """Return a constructor for the training or validation environment."""
    def _init():
        env = env_class(
            n_features=n_features,
            feature_names=sequencer.feature_names,
            seed=cli_conf.seed,
            embedding_dim=model_conf.latent_dim,
            episode_length=cli_conf.episode_length,
            X_train=X_train,
            X_val=X_val,
            sequencer=sequencer,
            eval_mode=False,
            device='cuda',
            patient_sampler=None,
            initial_feature=first_feature_map[dataset_name],
            ep_curr=ep_curr,
            reward_type=rew_type,
            rew_strength=rew_strength,
            high_rew_length=high_rew_length,
            **env_kwargs
        )
        if is_eval:
            env.eval_mode = True
            env.patient_sampler = FixedEvalSampler(fixed_eval_indices)

        # SB3 resets the environment after construction.
        log_prefix = 'eval_' if is_eval else ''
        return Monitor(env, filename=f'{run_path}/logs/{log_prefix}{rank}')
    return _init


if __name__ == '__main__':

    env_map = {
        'base_rl_chg': BaseRLChg,
    }

    cli_conf = OmegaConf.from_cli()
    env_class = env_map[cli_conf.env_name]
    env_name = cli_conf.env_name

    if hasattr(cli_conf, 'env_kwargs'):
        if os.path.exists(cli_conf.env_kwargs):
            env_kwargs = OmegaConf.load(cli_conf.env_kwargs)

            env_kwargs = OmegaConf.to_container(env_kwargs, resolve=True)
        elif isinstance(cli_conf.env_kwargs, dict):
            env_kwargs = cli_conf.env_kwargs
        else:
            env_kwargs = {}
    else:
        env_kwargs = {}

    dataset_name = cli_conf.dataset_name

    (X_train, y_train), (X_val, y_val), (X_test, y_test), num_classes = load_dataset(dataset_name)
    n_features = X_train.shape[1]

    if hasattr(cli_conf, 'seed'):
        set_seed(cli_conf.seed)
    else:
        seed = 42
        cli_conf.seed = seed
        set_seed(seed)
        logger.warning(f"No seed provided in CLI; defaulting to seed={seed}")

    seed_str = f'seed_{cli_conf.seed}'

    method_kwargs = {'X_val': X_val, 'y_val': y_val, 'X_train': X_train, 'y_train': y_train}

    model, probe, model_conf = load_model_instances(dataset_name, seed_str, X_train, y_train, num_classes)

    sequencer = MNISTSequencer(
        encoder=model,
        probe=probe,
        n_features=n_features,
        feature_names=[f"pixel_{i}" for i in range(n_features)],
        seed=cli_conf.seed,
        all_data=X_test,
        all_labels=y_test,
        dataset_name=dataset_name,
        num_classes=num_classes,
        **method_kwargs,
    )

    if not hasattr(cli_conf, 'rl_kwargs'):
        cli_conf.rl_kwargs = {}
    rl_kwargs = OmegaConf.to_container(cli_conf.rl_kwargs, resolve=True)
    logger.debug(f"Using RL kwargs from CLI: {rl_kwargs}")

    run_path = f'rl/debug_rl_runs/{env_name}/{dataset_name}/seed_{cli_conf.seed}/'
    run_path += f'EL_{cli_conf.episode_length}/{datetime.datetime.now().strftime("%d%m")}'

    n_eval_points = rl_kwargs.get('n_eval_points', 100)
    n_eval_points = min(n_eval_points, X_val.shape[0])
    rl_kwargs['n_eval_points'] = n_eval_points
    logger.debug(f'n_eval_points set to {n_eval_points}')

    rew_type = rl_kwargs.get('reward_type', 'early_bonus')
    logger.debug(f'reward_type set to {rew_type}')
    rl_kwargs['reward_type'] = rew_type

    ep_curr = rl_kwargs.get('ep_curr', False)
    logger.debug(f'ep_curr set to {ep_curr}')
    rl_kwargs['ep_curr'] = ep_curr

    rew_strength = rl_kwargs.get('rew_strength', 1.5)
    logger.debug(f'rew_strength set to {rew_strength}')
    rl_kwargs['rew_strength'] = rew_strength

    high_rew_length = rl_kwargs.get('high_rew_length', None)
    if high_rew_length is not None:
        logger.debug(f'high_rew_length set to {high_rew_length}')
        rl_kwargs['high_rew_length'] = high_rew_length
    else:
        logger.warning(f'Setting high_rew_length to 5')
        high_rew_length = 5
        rl_kwargs['high_rew_length'] = high_rew_length

    logger.info(f"Reward type: {rew_type}, ep_curr: {ep_curr}, rew_strength: {rew_strength}")

    kwargs_str = '_'.join([f'{k}_{v}' for k, v in rl_kwargs.items()])
    run_path = os.path.join(run_path, kwargs_str)
    run_path = str(cli_conf.get('run_dir', run_path))
    if os.path.isdir(run_path) and os.listdir(run_path):
        raise FileExistsError(f"Run directory is not empty: {run_path}. Choose a fresh run_dir=... for new training.")
    os.makedirs(run_path, exist_ok=True)
    resolved_config = OmegaConf.merge(cli_conf, {'env_kwargs': env_kwargs, 'rl_kwargs': rl_kwargs})
    OmegaConf.save(resolved_config, os.path.join(run_path, 'config.yaml'), resolve=True)

    # Environment-only settings must not reach MaskablePPO.
    rl_kwargs.pop('n_eval_points', None)
    rl_kwargs.pop('reward_type', None)
    rl_kwargs.pop('ep_curr', None)
    rl_kwargs.pop('rew_strength', None)
    rl_kwargs.pop('high_rew_length', None)
    train_env = DummyVecEnv([_make_env(0)])

    train_env = VecNormalize(
        train_env,
        training=True,
        norm_obs=False,
        norm_reward=False,
    )

    # Select validation points without consuming RNG state.
    eval_indices = np.linspace(0, X_val.shape[0]-1, n_eval_points, dtype=np.int32).tolist()

    eval_env = DummyVecEnv([_make_env(0, is_eval=True, fixed_eval_indices=eval_indices)])
    eval_env = VecNormalize(
        eval_env,
        training=False,
        norm_obs=False,
        norm_reward=False,
    )

    eval_callback = TopKMaskableEvalCallback(
        eval_env,
        best_model_save_path=f'{run_path}/checkpoints/best_model/',
        n_eval_episodes=n_eval_points,
        eval_freq=min(2048, cli_conf.rl_kwargs.get('n_steps', 2048)),
        top_k=5,
        deterministic=True,
        render=False,
        warn=True,
        save_vecnormalize=True,
        save_prefix='eval_model',
        use_masking=True,
        verbose=1
    )

    logger.info(f"Creating RL model")
    default_rl_kwargs = {
        'verbose': 1,
        'seed': cli_conf.seed,
        'tensorboard_log': f'{run_path}/tensorboard/',
    }

    all_rl_kwargs = default_rl_kwargs.copy()
    all_rl_kwargs.update(rl_kwargs)

    rl_model = MaskablePPO(
        policy=MaskableMultiInputActorCriticPolicy,
        env=train_env,
        **all_rl_kwargs
    )
    progress_callback = ProgressBarCallback()
    callback_list = [progress_callback]

    callback_list.append(eval_callback)

    if bool(getattr(cli_conf, "use_wandb", False)):
        import wandb
        from wandb.integration.sb3 import WandbCallback

        os.makedirs("/tmp/wandb", exist_ok=True)
        wandb_config = {
            'env_name': env_name,
            'dataset_name': dataset_name,
            'seed': cli_conf.seed,
            'episode_length': cli_conf.episode_length,
        }

        logger.info("Initializing wandb run")
        wandb.init(
            project=str(getattr(cli_conf, "wandb_project", "echok-submission")),
            name=f'{env_name}_seed_{cli_conf.seed}_EL{cli_conf.episode_length}',
            dir="/tmp/wandb",
            config=wandb_config,
            sync_tensorboard=True,
        )

        callback_list.append(WandbCallback(verbose=2))
    callback_list = CallbackList(callback_list)
    logger.info(f"Starting RL training")
    rl_model.learn(
        total_timesteps=cli_conf.total_timesteps,
        callback=callback_list,
        use_masking=True
    )

    mean_rew, std_rew = evaluate_policy(
        rl_model,
        eval_env,
        n_eval_episodes=n_eval_points,
        deterministic=True,
        render=False,
        return_episode_rewards=True,
        use_masking=True
    )
    logger.info(f"[Final Eval] mean_reward={mean_rew} ± {std_rew}")

    logger.info("Saving final model...")
    os.makedirs(f'{run_path}/checkpoints/final_model', exist_ok=True)
    rl_model.save(f'{run_path}/checkpoints/final_model/PPO_model')
    train_env.save(f'{run_path}/checkpoints/final_model/vecnormalize.pkl')

    logger.info(f"Training complete! Results saved to: {run_path}")

