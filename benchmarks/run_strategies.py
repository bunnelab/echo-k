"""Evaluate saved ECHO-k feature orderings with the frozen probe."""

from loguru import logger
from omegaconf import OmegaConf
from benchmarks.evaluation import evaluate
from benchmarks.strategy import BaseRLSequencer


if __name__ == '__main__':
    with logger.catch(reraise=True):
        config = OmegaConf.from_cli()
        config.method_name = 'base_rl'
        evaluate(config, BaseRLSequencer)
