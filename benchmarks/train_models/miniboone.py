"""Train and evaluate MiniBooNE masked autoencoders and linear classifiers."""

import os
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class Config:
    """Architecture, normalization and training defaults for MiniBooNE."""
    data_dir = "data/miniboone"
    standardize = True
    dataset_name = "miniboone"

    min_observed = 1

    batch_size = 2048

    latent_dim = 128
    hidden_dim = 256
    ae_epochs = 100
    ae_lr = 1e-3
    ae_weight_decay = 1e-4
    ae_val_every = 2
    ae_patience = 10

    probe_epochs = 50
    probe_lr = 2e-2
    probe_weight_decay = 1e-4

    use_amp = True
    use_compile = False
    seed = 84

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    """Seed PyTorch and NumPy."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def maybe_enable_speedups(config: Config):
    """Enable cuDNN autotuning and TF32 matmuls on CUDA."""
    if config.device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


@torch.no_grad()
def create_random_mask_vectorized(
    batch_size: int,
    num_features: int,
    num_observed,
    device,
    dtype=torch.float16,
):
    """Sample binary feature masks on the requested device.

    Parameters
    ----------
    batch_size : int
        Number of masks.
    num_features : int
        Number of available features per mask.
    num_observed : int or tuple of (int, int)
        Fixed observed count, or inclusive lower and upper bounds.
    device : str or torch.device
        Device used for random draws and mask construction.
    dtype : torch.dtype, optional
        Output mask dtype.

    Returns
    -------
    torch.Tensor, shape (batch_size, num_features)
        One for observed features and zero otherwise.
    """
    if isinstance(num_observed, tuple):
        min_obs, max_obs = num_observed
        n_obs = torch.randint(min_obs, max_obs + 1, (batch_size,), device=device)

        rand_vals = torch.rand(batch_size, num_features, device=device)
        idx = rand_vals.argsort(dim=1, descending=True)

        ranks = torch.arange(num_features, device=device).unsqueeze(0)
        top_mask = (ranks < n_obs.unsqueeze(1)).to(dtype)

        mask = torch.zeros(batch_size, num_features, device=device, dtype=dtype)
        mask.scatter_(1, idx, top_mask)
        return mask

    k = int(num_observed)
    rand_vals = torch.rand(batch_size, num_features, device=device)
    idx = rand_vals.topk(k, dim=1).indices
    mask = torch.zeros(batch_size, num_features, device=device, dtype=dtype)
    mask.scatter_(1, idx, 1.0)
    return mask


def load_tabular_tensors(data_dir: str):
    """Read split tensors using the dataset name in the directory basename."""
    from benchmarks.utils import load_dataset
    return load_dataset(os.path.basename(data_dir))


def standardize_tabular(X_train, X_val, X_test, eps=1e-6):
    """Normalize all splits using training means and standard deviations.

    Parameters
    ----------
    X_train, X_val, X_test : torch.Tensor
        Feature matrices with a shared feature dimension.
    eps : float, optional
        Lower bound on each training standard deviation.

    Returns
    -------
    tuple of torch.Tensor
        Normalized training, validation and test features.
    """
    mu = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True).clamp_min(eps)
    return (X_train - mu) / std, (X_val - mu) / std, (X_test - mu) / std


class FastMaskedEncoder(nn.Module):
    """Encode concatenated masked features and their observation mask."""

    def __init__(self, num_features: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_features * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x, mask):
        combined = torch.cat([x * mask, mask], dim=1)
        return self.net(combined)


class FastMaskedDecoder(nn.Module):
    """Reconstruct tabular features with an unbounded linear output."""

    def __init__(self, latent_dim: int, hidden_dim: int, num_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_features),
        )

    def forward(self, z):
        return self.net(z)


class MaskedAutoencoder(nn.Module):
    def __init__(self, num_features: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = FastMaskedEncoder(num_features, hidden_dim, latent_dim)
        self.decoder = FastMaskedDecoder(latent_dim, hidden_dim, num_features)

    def forward(self, x, mask):
        z = self.encoder(x, mask)
        x_recon = self.decoder(z)
        return x_recon, z


class LinearProbe(nn.Module):
    def __init__(self, latent_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, z):
        return self.fc(z)


def train_autoencoder_fast(model: MaskedAutoencoder, X_train, X_val, config: Config):
    """Fit the tabular autoencoder and restore its best validation weights."""
    print("\n" + "=" * 60)
    print("Training Masked Autoencoder (TABULAR, FAST)")
    print("=" * 60)

    device = config.device
    use_amp = config.use_amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    X_train = X_train.to(device, non_blocking=True)
    X_val   = X_val.to(device, non_blocking=True)

    D = X_train.shape[1]
    min_obs = config.min_observed
    max_obs = D

    opt = optim.AdamW(
        model.parameters(),
        lr=config.ae_lr,
        weight_decay=config.ae_weight_decay,
        fused=(device.type == "cuda"),
    )
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.ae_epochs)

    best_val = float("inf")
    bad_checks = 0
    best_path = f"checkpoints/{config.dataset_name}/seed_{config.seed}/best_ae_model.pt"
    os.makedirs(os.path.dirname(best_path), exist_ok=True)
    n_train = X_train.shape[0]
    n_val = X_val.shape[0]

    mask_dtype = torch.float16 if use_amp else torch.float32

    for epoch in range(config.ae_epochs):
        t0 = time.time()
        model.train()

        perm = torch.randperm(n_train, device=device)
        loss_sum = 0.0
        steps = 0

        for i in range(0, n_train, config.batch_size):
            idx = perm[i:i + config.batch_size]
            x = X_train[idx]

            mask = create_random_mask_vectorized(
                x.size(0), D, (min_obs, max_obs), device, dtype=mask_dtype
            )

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                x_recon, _ = model(x, mask.to(dtype=x.dtype))
                loss = F.mse_loss(x_recon, x)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            loss_sum += loss.item()
            steps += 1

        train_loss = loss_sum / max(1, steps)
        sched.step()

        do_val = (epoch == 0) or ((epoch + 1) % config.ae_val_every == 0)
        if do_val:
            model.eval()
            val_sum = 0.0
            val_steps = 0

            with torch.no_grad():
                for i in range(0, n_val, config.batch_size):
                    x = X_val[i:i + config.batch_size]
                    mask = create_random_mask_vectorized(
                        x.size(0), D, (min_obs, max_obs), device, dtype=mask_dtype
                    )
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        x_recon, _ = model(x, mask.to(dtype=x.dtype))
                        loss = F.mse_loss(x_recon, x)
                    val_sum += loss.item()
                    val_steps += 1

            val_loss = val_sum / max(1, val_steps)

            if val_loss < best_val:
                best_val = val_loss
                bad_checks = 0
                torch.save(model.state_dict(), best_path)
            else:
                bad_checks += 1

            dt = time.time() - t0
            print(
                f"Epoch {epoch+1:02d}/{config.ae_epochs} | "
                f"train {train_loss:.6f} | val {val_loss:.6f} | time {dt:.2f}s"
            )

            if bad_checks >= config.ae_patience:
                print("Early stopping AE.")
                break
        else:
            dt = time.time() - t0
            print(
                f"Epoch {epoch+1:02d}/{config.ae_epochs} | "
                f"train {train_loss:.6f} | time {dt:.2f}s"
            )

    model.load_state_dict(torch.load(best_path, map_location=device))
    return best_val


def train_probe_fast(
    encoder: nn.Module,
    probe: nn.Module,
    X_train,
    y_train,
    X_val,
    y_val,
    config: Config,
    num_classes: int,
    patience: int = 15,
):
    """Fit a classifier on frozen embeddings until validation stalls.

    Notes
    -----
    Stopping is controlled by `patience`, not ``config.probe_epochs``.
    The checkpoint with the highest validation accuracy is restored.
    """
    print("\n" + "=" * 60)
    print("Training Linear Probe (TABULAR, FAST)")
    print("=" * 60)

    device = config.device
    use_amp = config.use_amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    X_train = X_train.to(device, non_blocking=True)
    y_train = y_train.to(device, non_blocking=True)
    X_val   = X_val.to(device, non_blocking=True)
    y_val   = y_val.to(device, non_blocking=True)

    D = X_train.shape[1]
    min_obs = config.min_observed
    max_obs = D

    opt = optim.AdamW(
        probe.parameters(),
        lr=config.probe_lr,
        weight_decay=config.probe_weight_decay,
        fused=(device.type == "cuda"),
    )

    best_val = 0.0
    best_path = f"checkpoints/{config.dataset_name}/seed_{config.seed}/best_probe_model.pt"

    n_train = X_train.shape[0]
    n_val = X_val.shape[0]

    mask_dtype = torch.float16 if use_amp else torch.float32
    count = 0
    epoch = 0
    while count < patience:
        t0 = time.time()
        probe.train()

        perm = torch.randperm(n_train, device=device)
        correct = 0
        total = 0
        loss_sum = 0.0
        steps = 0

        for i in range(0, n_train, config.batch_size):
            idx = perm[i:i + config.batch_size]
            x = X_train[idx]
            y = y_train[idx]

            mask = create_random_mask_vectorized(
                x.size(0), D, (min_obs, max_obs), device, dtype=mask_dtype
            )

            opt.zero_grad(set_to_none=True)

            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=use_amp):
                    z = encoder(x, mask.to(dtype=x.dtype))

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = probe(z)
                loss = F.cross_entropy(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            loss_sum += loss.item()
            steps += 1

            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        train_acc = 100.0 * correct / total
        train_loss = loss_sum / max(1, steps)

        probe.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for i in range(0, n_val, config.batch_size):
                x = X_val[i:i + config.batch_size]
                y = y_val[i:i + config.batch_size]
                mask = create_random_mask_vectorized(
                    x.size(0), D, (min_obs, max_obs), device, dtype=mask_dtype
                )
                with torch.cuda.amp.autocast(enabled=use_amp):
                    z = encoder(x, mask.to(dtype=x.dtype))
                    logits = probe(z)

                pred = logits.argmax(dim=1)
                val_correct += (pred == y).sum().item()
                val_total += y.size(0)

        val_acc = 100.0 * val_correct / val_total

        if val_acc > best_val:
            best_val = val_acc
            torch.save(probe.state_dict(), best_path)
            count = 0
        else:
            count += 1

        dt = time.time() - t0
        print(
            f"Epoch {epoch+1:02d}/{config.probe_epochs} | "
            f"loss {train_loss:.4f} | train {train_acc:.2f}% | val {val_acc:.2f}% | time {dt:.2f}s"
        )

    probe.load_state_dict(torch.load(best_path, map_location=device))
    return best_val


@torch.no_grad()
def evaluate_vs_num_features(
    encoder,
    probe,
    X_test,
    y_test,
    config: Config,
    feature_counts,
):
    """Return feature-count and test-accuracy pairs for random masks."""
    print("\n" + "=" * 60)
    print("Test Evaluation vs Feature Budget (TABULAR)")
    print("=" * 60)

    device = config.device
    use_amp = config.use_amp and device.type == "cuda"

    encoder.eval()
    probe.eval()

    X_test = X_test.to(device, non_blocking=True)
    y_test = y_test.to(device, non_blocking=True)

    D = X_test.shape[1]
    n_test = X_test.shape[0]

    mask_dtype = torch.float16 if use_amp else torch.float32
    results = []

    for k in feature_counts:
        k = min(int(k), D)
        correct = 0
        total = 0

        for i in range(0, n_test, config.batch_size):
            x = X_test[i:i + config.batch_size]
            y = y_test[i:i + config.batch_size]

            mask = create_random_mask_vectorized(
                x.size(0), D, k, device, dtype=mask_dtype
            )

            with torch.cuda.amp.autocast(enabled=use_amp):
                z = encoder(x, mask.to(dtype=x.dtype))
                logits = probe(z)

            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        acc = 100.0 * correct / total
        results.append((k, acc))
        print(f"{k:4d} features -> {acc:.2f}%")

    return results


def plot_accuracy_curve(results, out_path="accuracy_vs_features.png"):
    import matplotlib.pyplot as plt

    feats, accs = zip(*results)
    plt.figure(figsize=(9, 5))
    plt.plot(feats, accs, marker="o", linewidth=2)
    plt.xlabel("Number of Observed Features")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Accuracy vs Feature Budget (Tabular)")
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    config = Config()
    set_seed(config.seed)
    maybe_enable_speedups(config)

    print(f"Device: {config.device}")
    print(f"AMP: {config.use_amp and config.device.type == 'cuda'}")

    (X_train, y_train), (X_val, y_val), (X_test, y_test), num_classes = load_tabular_tensors(config.data_dir)

    X_train = X_train.float()
    X_val   = X_val.float()
    X_test  = X_test.float()
    y_train = y_train.long()
    y_val   = y_val.long()
    y_test  = y_test.long()

    if config.standardize:
        X_train, X_val, X_test = standardize_tabular(X_train, X_val, X_test)

    N, D = X_train.shape

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"Num features D = {D}, num_classes = {num_classes}")

    model = MaskedAutoencoder(num_features=D, hidden_dim=config.hidden_dim, latent_dim=config.latent_dim).to(config.device)
    probe = LinearProbe(latent_dim=config.latent_dim, num_classes=num_classes).to(config.device)

    if config.use_compile and hasattr(torch, "compile"):
        model = torch.compile(model)
        probe = torch.compile(probe)

    print(f"AE params:    {sum(p.numel() for p in model.parameters()):,}")
    print(f"Probe params: {sum(p.numel() for p in probe.parameters()):,}")

    t_start = time.time()

    best_ae_path = f"checkpoints/{config.dataset_name}/seed_{config.seed}/best_ae_model.pt"
    if os.path.exists(best_ae_path):
        print(f"\nLoading existing {best_ae_path}")
        model.load_state_dict(torch.load(best_ae_path, map_location=config.device))
        best_val_loss = float("nan")
    else:
        best_val_loss = train_autoencoder_fast(model, X_train, X_val, config)
        print(f"Best AE val MSE: {best_val_loss:.6f}")

    best_val_acc = train_probe_fast(
        model.encoder, probe,
        X_train, y_train,
        X_val, y_val,
        config,
        num_classes=num_classes
    )
    print(f"Best Probe val acc: {best_val_acc:.2f}%")

    feature_counts = sorted(set([
        1,
       5,
       10,
       20
    ]))

    results = evaluate_vs_num_features(model.encoder, probe, X_test, y_test, config, feature_counts)
    plot_accuracy_curve(results, out_path=f"checkpoints/{config.dataset_name}/seed_{config.seed}/accuracy_vs_features.png")

    dt = time.time() - t_start
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total time: {dt:.2f}s")
    if not math.isnan(best_val_loss):
        print(f"Best AE val MSE: {best_val_loss:.6f}")
    print(f"Final test acc @ {results[-1][0]} feats: {results[-1][1]:.2f}%")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        Config.seed = int(sys.argv[1])
    os.makedirs(f"checkpoints/{Config.dataset_name}/seed_{Config.seed}", exist_ok=True)
    main()
