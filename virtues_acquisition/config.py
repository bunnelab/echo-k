"""Configuration loading and saving."""

from pathlib import Path

from omegaconf import OmegaConf


def load_config(overrides):
    """Load a YAML config (``config=...``) and apply ``key=value`` overrides."""
    cli = OmegaConf.from_dotlist(overrides)
    path = cli.pop("config", str(Path(__file__).parent / "configs/nsclc.yaml"))
    config = OmegaConf.merge(OmegaConf.load(path), cli)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    return config


def policy_contract(config):
    """Return the settings a trained policy depends on.

    Rollout compares these with the current config to avoid running a policy
    on a different panel, initial marker, backbone or preprocessing.
    """
    resolved = OmegaConf.to_container(config, resolve=True)
    return {
        "observation_version": 1,
        "markers": resolved["data"]["markers"],
        "initial_marker": resolved["initial_marker"],
        "episode_length": resolved["episode_length"],
        "model": resolved["model"],
        "embedding": resolved["embedding"],
        "preprocessing": resolved["data"]["spora"],
    }


def save_config(config, output_dir, name="config.yaml"):
    """Save the resolved config to ``output_dir/name``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output_dir / name, resolve=True)
