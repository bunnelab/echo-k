"""Run controlled benchmarks from the repository root."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    scripts = {
        "prepare": "create_data.sh",
        "train-backbone": "train_model.sh",
        "train-rl": "train_rl.sh",
        "replay": "replay_rl.sh",
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[*scripts, "rollout"])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.command != "rollout" and args.args:
        args.args[0] = {"mnist": "mnist_14", "fmnist": "fmnist_14"}.get(args.args[0], args.args[0])
    if args.command == "rollout":
        if not args.args:
            parser.error("rollout requires a run directory")
        command = [sys.executable, "-m", "benchmarks.rl.rollout", *args.args]
    else:
        command = ["bash", str(root / "benchmarks/scripts" / scripts[args.command]), *args.args]
    raise SystemExit(subprocess.call(command, cwd=root))


if __name__ == "__main__":
    main()
