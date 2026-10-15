# Measure Less, Know More: Self-Supervised Test-Time Feature Acquisition

*[[Paper]](https://arxiv.org/abs/2610.03454) | [[OpenReview]](https://openreview.net/forum?id=bXoyojlawt) | [[Cite]](#citation)*

*Authors:* Eeshaan Jain, Linus Bleistein, Bart Deplancke, Charlotte Bunne

Research code for **ECHO-k** (NeurIPS 2026).

## Abstract

Recent progress in multimodal, high-dimensional learning has enabled foundation models to process heterogeneous, large-scale data. However, at test time, acquiring all features or modalities can be prohibitively costly and often redundant. Sequentially selecting informative modalities is therefore critical, yet challenging when the downstream task or prediction target is unknown. To this end, we introduce ECHO-k, a task-agnostic and self-supervised learning principle for modality acquisition: we use a deep model's internal pretrained representations (e.g., from a foundation model) as proxy targets that summarize cross-modal information. We provide theoretical guarantees in a stylized linear setting that motivate a reinforcement learning (RL) policy for sequential modality selection. Across task-agnostic and label-free acquisition baselines, ECHO-k consistently improves budgeted downstream performance across diverse foundation-model backends. Our method provides a principled route to cost-aware test-time deployment, with implications for any multimodal system where measurements are expensive or time-constrained, and downstream tasks unknown a priori.

<p align="center">
  <img src=".github/echo-k.png" width="700" alt="ECHO-k selects successive measurements to bring a partial representation closer to the full-view representation in a frozen model's latent space.">
</p>

## Installation

Clone the repository with its [VirTues](https://github.com/bunnelab/virtues) and [spora-io](https://github.com/bunnelab/spora-io) submodules:

```bash
git clone --recurse-submodules https://github.com/bunnelab/echo-k.git
cd echo-k
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For multiplex imaging, install the VirTues dependencies and download the pretrained [VirTues](https://huggingface.co/bunnelab/virtues) backbone:

```bash
bash virtues_acquisition/setup.sh
bash virtues_acquisition/run.sh download-model
```

## Usage

### 1. Prepare your data

Follow the [spora documentation](https://spora.epfl.ch/docs-data.html) to download a dataset or prepare your own.

### 2. Configure ECHO-k

Refer to [virtues_acquisition/configs/spora.yaml](virtues_acquisition/configs/spora.yaml) for dataset paths, model settings and acquisition parameters.

### 3. Train and run acquisition

```bash
# Verify the setup by embedding one tissue from each split
bash virtues_acquisition/run.sh check config=virtues_acquisition/configs/spora.yaml

# Train the acquisition policy (the VirTues backbone stays frozen)
bash virtues_acquisition/run.sh train config=virtues_acquisition/configs/spora.yaml

# Acquire markers for each test tissue with the best validation checkpoint
bash virtues_acquisition/run.sh rollout config=virtues_acquisition/configs/spora.yaml
```

### 4. Use the acquired representations

```python
import torch

result = torch.load("<run_dir>/rollouts/ppo_test.pt", map_location="cpu", weights_only=True)

k = 5  # acquisition budget
for tissue_id, tissue in result["tissues"].items():
    # Markers in acquisition order, starting with the initial marker
    markers = [result["markers"][i] for i in tissue["order"]]
    # Tissue embedding after acquiring the first k markers
    embedding = tissue["embeddings"][k - 1]
```

For the MNIST, Fashion-MNIST and MiniBooNE examples, see the [benchmark guide](benchmarks/README.md).

## Citation

If you find our work useful in your research or if you use parts of this code, please consider citing our [paper](https://arxiv.org/abs/2610.03454):

```bibtex
@inproceedings{jain2026measure,
  title = {{Measure Less, Know More: Self-Supervised Test-Time Feature Acquisition}},
  author = {Jain, Eeshaan and Bleistein, Linus and Deplancke, Bart and Bunne, Charlotte},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems (NeurIPS)},
  year = {2026},
  url = {https://openreview.net/forum?id=bXoyojlawt}
}
```

## Acknowledgements

This work builds on [VirTues](https://github.com/bunnelab/virtues#reference) and [spora-io](https://github.com/bunnelab/spora-io). Policies are trained with [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and [sb3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib).

## License and Terms of Use

Copyright (c) ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
Laboratory of Artificial Intelligence in Molecular Medicine, 2026

This repository is released under the MIT License; see [`LICENSE`](LICENSE). VirTues, spora-io and the [VirTues model weights](virtues_acquisition/README.md#model-weights) have their own licenses.

## Contact

For questions, please open an [issue](https://github.com/bunnelab/echo-k/issues).
