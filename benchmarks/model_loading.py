"""Load the trained benchmark backbones and probes."""

import torch

# Initial feature of each dataset, observed for free.
first_feature_map = {
    'mnist_14': 0,
    'fmnist_14': 0,
    'miniboone': 19,
}


def load_model_instances(dataset_name, seed_str, X_train, y_train, num_classes):
    """Load a backbone and probe from ``checkpoints/<dataset_name>/<seed_str>/``.

    Parameters
    ----------
    dataset_name : {'mnist_14', 'fmnist_14', 'miniboone'}
        Dataset.
    seed_str : str
        Checkpoint directory name, such as ``seed_42``.
    X_train : torch.Tensor, shape (n_samples, n_features)
        Training features. Only the number of features is used, for MiniBooNE.
    y_train : torch.Tensor
        Unused.
    num_classes : int
        Number of classes of the MiniBooNE probe. Image probes have ten.

    Returns
    -------
    model : torch.nn.Module
        Masked autoencoder, in evaluation mode.
    probe : torch.nn.Module
        Linear probe, in evaluation mode.
    model_conf : object
        The dataset's ``Config``.
    """
    if dataset_name == 'mnist_14':
        from benchmarks.train_models.mnist2 import Config, MaskedAutoencoder, LinearProbe
        model_conf = Config()
        model = MaskedAutoencoder(model_conf.num_features, model_conf.hidden_dim, model_conf.latent_dim).to(model_conf.device)
        probe = LinearProbe(model_conf.latent_dim).to(model_conf.device)
    elif dataset_name == 'fmnist_14':
        from benchmarks.train_models.fmnist import Config, MaskedAutoencoder, LinearProbe
        model_conf = Config()
        model = MaskedAutoencoder(model_conf.num_features, model_conf.hidden_dim, model_conf.latent_dim).to(model_conf.device)
        probe = LinearProbe(model_conf.latent_dim).to(model_conf.device)
    elif dataset_name == 'miniboone':
        from benchmarks.train_models.miniboone import Config, MaskedAutoencoder, LinearProbe
        model_conf = Config()
        model = MaskedAutoencoder(num_features=X_train.shape[1], hidden_dim=model_conf.hidden_dim, latent_dim=model_conf.latent_dim).to(model_conf.device)
        probe = LinearProbe(latent_dim=model_conf.latent_dim, num_classes=num_classes).to(model_conf.device)
    else:
        raise ValueError(f"Dataset {dataset_name} not supported in this function.")

    model.load_state_dict(torch.load(f'checkpoints/{dataset_name}/{seed_str}/best_ae_model.pt', map_location=model_conf.device))
    probe.load_state_dict(torch.load(f'checkpoints/{dataset_name}/{seed_str}/best_probe_model.pt', map_location=model_conf.device))

    model.eval()
    probe.eval()

    return model, probe, model_conf
