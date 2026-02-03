# Controlled benchmarks

Benchmarks on MNIST-14 and Fashion-MNIST-14 (14×14 images) and MiniBooNE (20 tabular features), each with its own masked-autoencoder backbone and probe. The initial feature is pixel 0 for the image datasets and feature 19 for MiniBooNE.

## Quick start

```bash
# Prepare the data, then train the backbone and probe
bash benchmarks/run.sh prepare mnist_14 42
bash benchmarks/run.sh train-backbone mnist_14 42

# Train an ECHO-k policy for 300k steps, acquiring 10 features after the initial one
bash benchmarks/run.sh train-rl mnist_14 42 10 300000 base_rl_chg run_dir=runs/mnist_14_42

# Acquire features for each test point with the five best validation checkpoints
bash benchmarks/run.sh rollout runs/mnist_14_42

# Evaluate an acquisition ordering with the frozen probe
bash benchmarks/run.sh replay mnist_14 runs/mnist_14_42/rollouts/rollout_ckpt_<step>.pkl 42
```

`rollout` logs the validation reward of each checkpoint; we report the one with the highest reward.

Use `fmnist_14` for Fashion-MNIST. For MiniBooNE:

```bash
bash benchmarks/run.sh prepare miniboone
bash benchmarks/run.sh train-backbone miniboone 42
bash benchmarks/run.sh train-rl miniboone 42 7 300000 base_rl_chg run_dir=runs/miniboone_42
```

`prepare miniboone` downloads the [UCI MiniBooNE data](https://doi.org/10.24432/C5QC87) (Byron Roe, CC BY 4.0). To use a local copy:

```bash
# Raw UCI file
bash benchmarks/run.sh prepare miniboone 4903 /path/to/MiniBooNE_PID.txt

# Processed tensors (X_{train,val,test}_cdf.pt and y_{train,val,test}.pt)
bash benchmarks/run.sh prepare miniboone 4903 /path/to/processed_miniboone
```

## Commands

| Command | Arguments (defaults) |
|---|---|
| `prepare` | dataset, data seed (42 for images, 4903 for MiniBooNE), MiniBooNE source |
| `train-backbone` | dataset, seed (42) |
| `train-rl` | dataset (`mnist_14`), seed (42), acquisition budget (10), training steps (300000), environment (`base_rl_chg`) |
| `rollout` | run directory |
| `replay` | dataset, rollout file, seed (42), mode (`debug`) |

`prepare miniboone`, `train-rl` and `replay` accept further `key=value` overrides, for example PPO settings:

```bash
bash benchmarks/run.sh train-rl mnist_14 42 10 300000 base_rl_chg rl_kwargs.n_steps=1024
```

## Evaluation

Compute the accuracy at each budget from the replay results:

```python
import pickle

import numpy as np

with open("<run_dir>/debug_runs/results_ckpt_<step>.pkl", "rb") as handle:
    results = pickle.load(handle)

states = results["seed_42"][0]  # checkpoint seed, first evaluation run
correct = np.stack([
    (state["model_predictions"] == state["current_true_label"]).numpy()
    for state in states
])
accuracy = correct.mean(axis=0)  # accuracy[t - 1]: accuracy after t features, including the initial one
```

## Outputs

| Path | Contents |
|---|---|
| `data/<dataset>/` | Prepared tensors |
| `checkpoints/<dataset>/seed_<seed>/` | Backbone and probe weights |
| `<run_dir>/` | Policy checkpoints and `config.yaml` |
| `<run_dir>/rollouts/rollout_ckpt_<step>.pkl` | Feature ordering for each test point |
| `<run_dir>/debug_runs/results_ckpt_<step>.pkl` | Probe predictions at each budget |
