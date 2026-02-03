"""Roll out the best checkpoints of a benchmark run in parallel processes."""

import sys
from typing import Dict, Tuple, List
from multiprocessing import Pool

from loguru import logger

from benchmarks.rl.checkpoints import find_best_checkpoints, parse_run_path as _parse_run_path
from benchmarks.rl.policy_rollout import env_map, perform_rollout

DATASET_NAME = ""
ENV_NAME = ""
SEED = ""
EL = ""


def parse_run_path(run_path: str) -> Dict:
    """Read the run configuration and set the module-level run fields."""
    global DATASET_NAME, ENV_NAME, SEED, EL
    config = _parse_run_path(run_path, env_names=env_map)
    DATASET_NAME, ENV_NAME, SEED, EL = (
        config[key] for key in ("dataset_name", "env_name", "seed", "episode_length")
    )
    return config


def perform_rollout_wrapper(args: Tuple) -> Tuple[int, str, str]:
    """Run :func:`perform_rollout` in a worker; return ``(step, path, error)``."""
    step, reward, run_path, env_kwargs, force_rerun = args
    try:
        rollout_path = perform_rollout(
            run_path=run_path,
            ckpt_num=step,
            env_kwargs=env_kwargs,
            force_rerun=force_rerun
        )
        return (step, rollout_path, None)
    except Exception as e:
        import traceback
        return (step, None, f"{str(e)}\n{traceback.format_exc()}")


def main_rollout(
    run_path: str,
    top_k: int = 5,
    env_kwargs: Dict = None,
    force_rerun: bool = False,
    n_workers: int = None
) -> List[str]:
    """Roll out the ``top_k`` best checkpoints, one process per checkpoint.

    Parameters
    ----------
    run_path : str
        Training run directory.
    top_k : int, optional
        Number of checkpoints.
    env_kwargs : dict, optional
        Extra environment arguments.
    force_rerun : bool, optional
        Recompute rollouts that already exist.
    n_workers : int, optional
        Number of processes. Defaults to one per checkpoint.

    Returns
    -------
    list of str
        Paths of the rollout files.
    """
    logger.info(f"Starting parallel main_rollout for {run_path}")

    # Sets DATASET_NAME, used below to launch the replays.
    config = parse_run_path(run_path)
    logger.info(f"Config: {config}")

    best_checkpoints = find_best_checkpoints(run_path, top_k=top_k)

    args_list = [
        (step, reward, run_path, env_kwargs or {}, force_rerun)
        for step, reward in best_checkpoints
    ]

    if n_workers is None:
        n_workers = len(best_checkpoints)
    n_workers = min(n_workers, len(best_checkpoints))

    logger.info(f"Running {len(best_checkpoints)} rollouts in parallel with {n_workers} workers")

    rollout_paths = []
    with Pool(processes=n_workers) as pool:
        results = pool.map(perform_rollout_wrapper, args_list)

    failures = []
    for step, path, error in results:
        if error:
            logger.error(f"Failed rollout for step {step}: {error}")
            failures.append(step)
        else:
            rollout_paths.append(path)
            logger.info(f"Completed rollout for step {step}: {path}")

    logger.info(f"\n{'='*60}")
    logger.info(f"Completed {len(rollout_paths)}/{len(best_checkpoints)} rollouts")
    logger.info(f"{'='*60}")

    if failures:
        raise RuntimeError(f"Rollouts failed for checkpoint steps {failures}; successful outputs were retained.")
    return rollout_paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run parallel rollouts for RL checkpoints")
    parser.add_argument("run_path", type=str, help="Path to the run directory")
    parser.add_argument("--top_k", type=int, default=5, help="Number of best checkpoints to rollout")
    parser.add_argument("--n_workers", type=int, default=None, help="Number of parallel workers (default: top_k)")
    parser.add_argument("--force_rerun", action="store_true", help="Force rerun even if rollouts exist")
    parser.add_argument("--skip_exp", action="store_true", help="Skip running experiments after rollouts")

    args = parser.parse_args()

    rps = main_rollout(
        run_path=args.run_path,
        top_k=args.top_k,
        force_rerun=args.force_rerun,
        n_workers=args.n_workers
    )

    if not args.skip_exp:
        import subprocess

        logger.info(f"Starting {len(rps)} experiments in parallel...")
        processes = []
        for rollout_file in rps:
            p = subprocess.Popen([
                sys.executable, '-m', 'benchmarks.run_strategies',
                'method_name=base_rl',
                f'dataset_name={DATASET_NAME}',
                f'method_kwargs.rollout_path={rollout_file}',
                'method_kwargs.mode=debug',
            ])
            processes.append((p, rollout_file))

        failed_experiments = []
        for p, rollout_file in processes:
            return_code = p.wait()
            if return_code != 0:
                logger.error(f"Experiment failed for {rollout_file} with return code {return_code}")
                failed_experiments.append(rollout_file)
            else:
                logger.info(f"Experiment completed for {rollout_file}")

        if failed_experiments:
            raise SystemExit(f"Replay failed for {failed_experiments}")
        logger.info("All experiments completed.")
