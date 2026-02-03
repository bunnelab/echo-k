"""Probe evaluation of benchmark feature orderings."""

import os
import pickle
from omegaconf import OmegaConf
from tqdm import tqdm
from loguru import logger
from benchmarks import model_loading, utils
from benchmarks.model_loading import first_feature_map


def evaluate(cli_conf, method_class):
    """Acquire every feature of every test point and save the probe outputs.

    Parameters
    ----------
    cli_conf : omegaconf.DictConfig
        ``dataset_name``, ``method_name`` and optionally ``method_kwargs``,
        ``num_iterations`` and ``seed_to_run``.
    method_class : type
        :class:`MNISTSequencer` subclass that chooses the features.

    Notes
    -----
    Iteration ``i`` seeds the global RNGs with ``i * 192``.
    """
    method_name = cli_conf.method_name
    dataset_name = cli_conf.dataset_name if hasattr(cli_conf, 'dataset_name') else 'mnist_14'
    logger.info(f'Running method {method_name} on dataset {dataset_name}')

    (X_train, y_train), (X_val, y_val), (X_test, y_test), num_classes = utils.load_dataset(dataset_name)
    n_features = X_test.shape[1]
    n_samples = X_test.shape[0]

    if hasattr(cli_conf, 'method_kwargs'):
        if isinstance(cli_conf.method_kwargs, str) and os.path.exists(cli_conf.method_kwargs):
            method_kwargs = OmegaConf.load(cli_conf.method_kwargs)
            method_kwargs = OmegaConf.to_container(method_kwargs, resolve=True)
        elif cli_conf.method_kwargs is not None:
            method_kwargs = cli_conf.method_kwargs
            method_kwargs = OmegaConf.to_container(method_kwargs, resolve=True)
        else:
            method_kwargs = {}
    else:
        method_kwargs = {}

    logger.debug(f'Found method kwargs: {method_kwargs}')
    method_kwargs.update({'X_val': X_val, 'y_val': y_val, 'X_train': X_train, 'y_train': y_train})

    if hasattr(cli_conf, 'num_iterations'):
        num_iterations = cli_conf.num_iterations
    else:
        num_iterations = 1

    model_checkpoint_dir = f'checkpoints/{dataset_name}/'
    valid_seeds = os.listdir(model_checkpoint_dir)
    valid_seeds = [s for s in valid_seeds if s.startswith('seed_')]

    if hasattr(cli_conf, 'seed_to_run'):
        seed_to_run = cli_conf.seed_to_run
        valid_seeds = [f'seed_{seed_to_run}']

    all_results = []
    logger.info(f"Running for {num_iterations} iterations.")
    for ni in range(num_iterations):
        utils.set_seed(ni * 192)
        results = {}
        logger.info(f"Running method {method_name} on dataset {dataset_name} for seeds: {valid_seeds}")

        pbar = tqdm(valid_seeds)
        for i, seed_str in enumerate(pbar):
            pbar.set_description(f"Seed {i+1}/{len(valid_seeds)}: {seed_str}")
            model, probe, model_conf = model_loading.load_model_instances(dataset_name, seed_str, X_train, y_train, num_classes)
            seed = int(seed_str.split('_')[-1])

            sequencer = method_class(
                encoder=model,
                probe=probe,
                n_features=n_features,
                feature_names=[f"pixel_{i}" for i in range(n_features)],
                seed=seed,
                all_data=X_test,
                all_labels=y_test,
                dataset_name=dataset_name,
                num_classes=num_classes,
                first_feature_index=first_feature_map[dataset_name],
                **method_kwargs,
            )
            results[seed_str] = []
            for idx in tqdm(range(n_samples), desc="Data points", leave=False):
                sequencer.start_new_data_point(idx)
                for step in range(n_features - 1):
                    new_feature = sequencer.query()
                    sequencer.post_query(new_feature)

                results[seed_str].append(
                    sequencer.return_current_state()
                )
                sequencer.end_current_data_point()

        all_results.append(results)

    if hasattr(sequencer, 'save_path'):
        save_dir = sequencer.save_path
        print(f"Saving results to {save_dir}")
    else:
        save_dir = f'results/{dataset_name}/{method_name}/results.pkl'
        os.makedirs(os.path.dirname(save_dir), exist_ok=True)
    # Primary output order: checkpoint seed, iteration, test point.
    restructured_results = {}
    for iteration_results in all_results:
        for seed_str, seed_data in iteration_results.items():
            if seed_str not in restructured_results:
                restructured_results[seed_str] = []
            restructured_results[seed_str].append(seed_data)

    save_dir2 = save_dir.replace('.pkl', f'_restructured.pkl')
    with open(f'{save_dir2}', 'wb') as f:
        pickle.dump(all_results, f)

    with open(f'{save_dir}', 'wb') as f:
        pickle.dump(restructured_results, f)

    resolved_config = OmegaConf.create({
        'dataset_name': dataset_name,
        'method_name': method_name,
        'checkpoint_seeds': valid_seeds,
        'num_iterations': num_iterations,
        'first_feature_index': first_feature_map[dataset_name],
        'method_kwargs': {
            key: value for key, value in method_kwargs.items()
            if key not in {'X_train', 'y_train', 'X_val', 'y_val'}
        },
    })
    OmegaConf.save(resolved_config, os.path.splitext(save_dir)[0] + '.yaml', resolve=True)
