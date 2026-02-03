"""ECHO-k marker acquisition with VirTues."""

import argparse

from omegaconf import OmegaConf

from .config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download-model", "prepare-tasks", "check", "embed", "train", "rollout"])
    parser.add_argument("overrides", nargs="*", help="config=path.yaml and OmegaConf key=value overrides")
    args = parser.parse_args()
    if args.command == "download-model":
        from .weights import download_weights
        options = OmegaConf.to_container(OmegaConf.from_dotlist(args.overrides), resolve=True)
        checkpoint = download_weights(**options)
        print(f"model.checkpoint={checkpoint}")
        return
    if args.command == "prepare-tasks":
        from .cords2024cancer import prepare_tasks
        options = OmegaConf.from_dotlist(args.overrides)
        path = options.pop("config", None)
        if path is not None:
            options = OmegaConf.merge(OmegaConf.load(path), options)
        print(prepare_tasks(**OmegaConf.to_container(options, resolve=True, throw_on_missing=True)))
        return
    config = load_config(args.overrides)
    from .data import load_datasets
    from .model import load_representation
    from .workflow import acquire, embed, seed_everything, train

    seed_everything(config.seed)
    datasets = load_datasets(config)
    representation = load_representation(config)
    if args.command == "check":
        for split, dataset in datasets.items():
            sample = dataset[0]
            z = representation.embed(sample)
            print(f"{split}: {len(dataset)} tissues; {len(dataset.markers)} markers; embedding shape {tuple(z.shape)}")
    elif args.command == "embed":
        print(embed(config, datasets[config.split], representation))
    elif args.command == "train":
        train(config, datasets, representation)
        print(f"Training outputs: {config.run_dir}")
    else:
        print(acquire(config, datasets, representation))


if __name__ == "__main__":
    main()
