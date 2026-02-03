"""Roll out the best checkpoints of a benchmark run on the test set."""

import sys
from typing import Dict, List

from loguru import logger

from benchmarks.rl.checkpoints import find_best_checkpoints, parse_run_path as _parse_run_path
from benchmarks.rl.policy_rollout import env_map, perform_rollout


def parse_run_path(run_path: str) -> Dict:
    """Return the run's environment, dataset, seed and episode length."""
    return _parse_run_path(run_path, env_names=env_map)


def main_rollout(
    run_path: str,
    top_k: int = 5,
    env_kwargs: Dict = None,
    force_rerun: bool = False
) -> List[str]:
    """Roll out the ``top_k`` checkpoints with the highest validation reward.

    A failed checkpoint does not stop the others; a ``RuntimeError`` listing
    the failed steps is raised at the end.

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

    Returns
    -------
    list of str
        Paths of the rollout files.
    """
    logger.info(f"Starting main_rollout for {run_path}")
    logger.info(f"Finding top {top_k} checkpoints by reward...")

    # Check each requested checkpoint, even when unrelated rollout files exist.
    best_checkpoints = find_best_checkpoints(run_path, top_k=top_k)

    rollout_paths = []
    failures = []
    for step, reward in best_checkpoints:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing checkpoint: step={step}, reward={reward:.6f}")
        logger.info(f"{'='*60}")

        try:
            rollout_path = perform_rollout(
                run_path=run_path,
                ckpt_num=step,
                env_kwargs=env_kwargs,
                force_rerun=force_rerun
            )
            rollout_paths.append(rollout_path)
            logger.info(f"✓ Successfully completed rollout for step {step}")
        except Exception as e:
            logger.error(f"✗ Failed to rollout checkpoint {step}: {e}")
            failures.append(step)
            continue

    logger.info(f"\n{'='*60}")
    logger.info(f"Completed {len(rollout_paths)}/{len(best_checkpoints)} rollouts")
    logger.info(f"{'='*60}")

    if failures:
        raise RuntimeError(f"Rollouts failed for checkpoint steps {failures}; successful outputs were retained.")
    return rollout_paths


if __name__ == "__main__":
    main_rollout(run_path=sys.argv[1], top_k=5, force_rerun=False)
