# ECHO-k with VirTues

Marker acquisition for multiplex imaging, using a frozen [VirTues](https://github.com/bunnelab/virtues) backbone and data loaded through [spora-io](https://github.com/bunnelab/spora-io). The example configuration targets the NSCLC cohort of `cords2024cancer`.

## Setup

```bash
bash virtues_acquisition/setup.sh
bash virtues_acquisition/run.sh download-model
```

`setup.sh` initializes the submodules, installs the dependencies and checks for FlashAttention. If FlashAttention is missing, install a build that matches your CUDA and PyTorch versions:

```bash
python -m pip install flash-attn --no-build-isolation

# Prebuilt wheel we used for Python 3.12, PyTorch 2.13 and CUDA 13.0 on Linux x86-64
python -m pip install https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.47/flash_attn-2.8.3+cu130torch2.13-cp312-cp312-linux_x86_64.whl
```

### Model weights

`download-model` fetches a pinned revision of the [VirTues weights](https://huggingface.co/bunnelab/virtues) to `checkpoints/virtues/<revision>/` and prints the path to set as `model.checkpoint`. Select a different backbone with `model_name`:

```bash
bash virtues_acquisition/run.sh download-model model_name=virtues-sp31
```

| Model | Weights license |
|---|---|
| `virtues-sp32` (default) | CC BY-NC 4.0 |
| `virtues-sp31` | MIT |
| `virtues-imc14` | CC BY-NC 4.0 |

### Marker embeddings

VirTues also needs one `[UniProtID].pt` embedding per marker, computed with ESM-2 (`esm2_t30_150M_UR50D`). The VirTues example dataset includes some under `ext/virtues/assets/example_dataset/marker_embeddings`; compute any missing ones following the [VirTues instructions](https://github.com/bunnelab/virtues#marker-embeddings).

## Configuration

Copy [`configs/nsclc.yaml`](configs/nsclc.yaml), or [`configs/spora.yaml`](configs/spora.yaml) for another spora dataset, and fill in the `???` fields:

| Field | Description |
|---|---|
| `data.spora.path` | Dataset root in the spora layout (metadata, images, segmentations and standardization statistics) |
| `data.splits_file` | CSV with `tissue_id`, `patient_id` and `split` (`train`, `val` or `test`); each patient must belong to one split |
| `data.markers` | Ordered marker panel, as spora `channel_name` values |
| `initial_marker` | Panel marker that is observed for free and acquired first |
| `model.checkpoint` | Path printed by `download-model` |
| `model.marker_embeddings_dir` | Directory of marker embeddings |

## Run

```bash
# Verify the setup by embedding one tissue from each split
bash virtues_acquisition/run.sh check config=/path/to/nsclc.yaml

# Train the acquisition policy (the VirTues backbone stays frozen)
bash virtues_acquisition/run.sh train config=/path/to/nsclc.yaml

# Acquire markers for each test tissue with the best validation checkpoint
bash virtues_acquisition/run.sh rollout config=/path/to/nsclc.yaml

# Embed tissues from all markers, or from a subset
bash virtues_acquisition/run.sh embed config=/path/to/nsclc.yaml split=train
bash virtues_acquisition/run.sh embed config=/path/to/nsclc.yaml split=test 'observed_markers=[MARKER_A,MARKER_B]'
```

To roll out a checkpoint other than the best one, set `policy_checkpoint`.

## Outputs

`<run_dir>/rollouts/ppo_<split>.pt` contains:

```python
{
    "markers": ("MARKER_A", "MARKER_B", ...),
    "method": "ppo",
    "tissues": {
        "<tissue_id>": {
            "order": [initial_marker_index, ...],  # all panel indices, in acquisition order
            "embeddings": tensor,                  # [n_markers, embedding_dim]
        },
    },
}
```

Row `t - 1` of `embeddings` is the tissue embedding after acquiring `t` markers, including the initial marker.

## Downstream evaluation on `cords2024cancer`

`prepare-tasks` builds the cancer-type (adenocarcinoma vs. squamous cell carcinoma) and grade labels, following [spora-bench](https://github.com/bunnelab/spora-bench/blob/515173e139adbcb4d755ad4cfcdb184ac716fc61/configs/benchmarks/tissue_level/cords2024cancer.yaml). Use the same `splits_file` as the acquisition run:

```bash
bash virtues_acquisition/run.sh prepare-tasks \
  config=virtues_acquisition/configs/cords2024cancer_tasks.yaml \
  data_dir=/path/to/cords2024cancer \
  splits_file=/path/to/splits.csv \
  output_dir=runs/virtues/cords2024cancer/tasks
```

Then join the rollout embeddings with the labels by tissue ID:

```python
import torch

from virtues_acquisition.cords2024cancer import load_tasks

tasks = load_tasks("/path/to/cords2024cancer", splits_file="/path/to/splits.csv")
result = torch.load("<run_dir>/rollouts/ppo_test.pt", map_location="cpu", weights_only=True)

ids = list(result["tissues"])
embeddings = torch.stack([result["tissues"][i]["embeddings"] for i in ids])  # [N, n_markers, dim]

for name, task in tasks.items():
    rows = task.align(ids)  # labelled tissues only
    X = embeddings[torch.tensor(rows.embedding_index.to_numpy())]
    y = torch.tensor(rows.target.to_numpy())
    # Evaluate a frozen probe for this task on X[:, k - 1] at each budget k
```
