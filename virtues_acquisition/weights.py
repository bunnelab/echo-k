"""Download pretrained VirTues weights from Hugging Face."""

from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "bunnelab/virtues"
DEFAULT_REVISION = "43fd00fce052c46f9e0cc1a87f42806620632319"


def download_weights(model_name="virtues-sp32", revision=DEFAULT_REVISION,
                     output_dir="checkpoints/virtues"):
    """Download a VirTues checkpoint and its licence.

    Parameters
    ----------
    model_name : {'virtues-sp32', 'virtues-sp31', 'virtues-imc14'}, optional
        Backbone to download.
    revision : str, optional
        Hugging Face revision of ``bunnelab/virtues``.
    output_dir : str or pathlib.Path, optional
        Files are saved under ``<output_dir>/<revision>/<model_name>/``.

    Returns
    -------
    pathlib.Path
        Path to ``model.safetensors``.
    """
    directory = Path(output_dir) / revision
    hf_hub_download(REPO_ID, f"{model_name}/LICENCE.md", revision=revision, local_dir=directory)
    return Path(hf_hub_download(REPO_ID, f"{model_name}/model.safetensors", revision=revision, local_dir=directory))
