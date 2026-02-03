"""Masked autoencoders and linear probes for MNIST and Fashion-MNIST."""

import os
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch import optim

class Config:
    """Architecture, masking and training defaults for image benchmarks."""
    img_size = 14
    num_features = 14 * 14
    batch_size = 512
    val_split = 0.1

    min_observed = 1
    max_observed = 196

    probe_min_observed = 20
    probe_max_observed = 196

    latent_dim = 256
    hidden_dim = 512
    ae_epochs = 60
    ae_lr = 1e-3

    probe_epochs = 50
    probe_lr = 5e-3

    use_amp = True
    patience = 15

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class FastMaskedEncoder(nn.Module):
    """Encode concatenated masked pixels and their observation mask."""

    def __init__(self, num_features, hidden_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_features * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, x, mask):
        combined = torch.cat([x * mask, mask], dim=1)
        return self.net(combined)


class FastMaskedDecoder(nn.Module):
    """Reconstruct image intensities with a sigmoid output layer."""

    def __init__(self, latent_dim, hidden_dim, num_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_features),
            nn.Sigmoid()
        )

    def forward(self, z):
        return self.net(z)


class MaskedAutoencoder(nn.Module):
    """Combine the image encoder and reconstruction decoder."""

    def __init__(self, num_features, hidden_dim, latent_dim):
        super().__init__()
        self.encoder = FastMaskedEncoder(num_features, hidden_dim, latent_dim)
        self.decoder = FastMaskedDecoder(latent_dim, hidden_dim, num_features)

    def forward(self, x, mask):
        z = self.encoder(x, mask)
        x_recon = self.decoder(z)
        return x_recon, z


class LinearProbe(nn.Module):
    """Map image embeddings to class logits."""

    def __init__(self, latent_dim, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, z):
        return self.fc(z)


def create_random_mask(batch_size, num_features, num_observed, device):
    """Sample binary masks with fixed or uniformly sampled feature counts.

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

    Returns
    -------
    torch.Tensor of float32, shape (batch_size, num_features)
        One for observed features and zero otherwise.
    """
    rand_vals = torch.rand(batch_size, num_features, device=device)

    if isinstance(num_observed, tuple):
        min_obs, max_obs = num_observed
        # Draw keys before counts to preserve the training RNG sequence.
        n_obs = torch.randint(min_obs, max_obs + 1, (batch_size, 1), device=device)

        ranks = rand_vals.argsort(dim=1).argsort(dim=1)

        mask = (ranks < n_obs).float()
    else:

        _, indices = torch.topk(rand_vals, num_observed, dim=1)
        mask = torch.zeros(batch_size, num_features, device=device)
        mask.scatter_(1, indices, 1.0)

    return mask


def load_tensors(dataset_name):
    """Read the six prepared image feature and label tensors."""
    X_train = torch.load(f"data/{dataset_name}/X_train.pt")
    y_train = torch.load(f"data/{dataset_name}/y_train.pt")
    X_val = torch.load(f"data/{dataset_name}/X_val.pt")
    y_val = torch.load(f"data/{dataset_name}/y_val.pt")
    X_test = torch.load(f"data/{dataset_name}/X_test.pt")
    y_test = torch.load(f"data/{dataset_name}/y_test.pt")
    return X_train, y_train, X_val, y_val, X_test, y_test


def train_autoencoder(model, X_train, y_train, X_val, y_val, config, *, checkpoint_dir):
    """Fit an image autoencoder and restore its best validation checkpoint.

    Notes
    -----
    Masks use the configured AE feature-count range. Validation runs after
    the first epoch and every fifth epoch, using fresh random masks.
    """
    print("\n" + "="*50)
    print("Training Masked Autoencoder")
    print("="*50)

    optimizer = optim.AdamW(model.parameters(), lr=config.ae_lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.ae_epochs)
    scaler = torch.amp.GradScaler('cuda') if config.use_amp and config.device.type == 'cuda' else None

    n_train, n_val = len(X_train), len(X_val)
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(config.ae_epochs):
        model.train()
        train_loss = 0.0
        n_batches = 0

        perm = torch.randperm(n_train)

        for i in range(0, n_train, config.batch_size):
            idx = perm[i:i + config.batch_size]
            x = X_train[idx].to(config.device, non_blocking=True)
            mask = create_random_mask(x.size(0), config.num_features,
                                      (config.min_observed, config.max_observed), config.device)

            optimizer.zero_grad(set_to_none=True)

            if scaler:
                with torch.amp.autocast('cuda'):
                    x_recon, _ = model(x, mask)
                    loss = F.mse_loss(x_recon, x)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                x_recon, _ = model(x, mask)
                loss = F.mse_loss(x_recon, x)
                loss.backward()
                optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        avg_train_loss = train_loss / n_batches
        scheduler.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            model.eval()
            val_loss = 0.0
            n_val_batches = 0

            with torch.no_grad():
                for i in range(0, n_val, config.batch_size):
                    x = X_val[i:i + config.batch_size].to(config.device, non_blocking=True)
                    mask = create_random_mask(x.size(0), config.num_features,
                                              (config.min_observed, config.max_observed), config.device)
                    x_recon, _ = model(x, mask)
                    val_loss += F.mse_loss(x_recon, x).item()
                    n_val_batches += 1

            avg_val_loss = val_loss / n_val_batches
            print(f"Epoch [{epoch+1}/{config.ae_epochs}] - Train: {avg_train_loss:.6f}, Val: {avg_val_loss:.6f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), f'{checkpoint_dir}/best_ae_model.pt')
            else:
                patience_counter += 1

            if patience_counter >= config.patience // 5:
                print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(torch.load(f'{checkpoint_dir}/best_ae_model.pt', weights_only=True))
    return best_val_loss


def train_probe(encoder, probe, X_train, y_train, X_val, y_val, config, *, checkpoint_dir):
    """Fit a linear probe on frozen embeddings and restore its best weights.

    Notes
    -----
    Training and validation use the probe-specific mask range. Checkpoint
    selection uses validation classification accuracy.
    """
    print("\n" + "="*50)
    print(f"Training Linear Probe (masking {config.probe_min_observed}-{config.probe_max_observed})")
    print("="*50)

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    optimizer = optim.AdamW(probe.parameters(), lr=config.probe_lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.probe_epochs)
    n_train, n_val = len(X_train), len(X_val)
    best_val_acc = 0.0

    for epoch in range(config.probe_epochs):
        probe.train()
        correct, total = 0, 0
        perm = torch.randperm(n_train)

        for i in range(0, n_train, config.batch_size):
            idx = perm[i:i + config.batch_size]
            x = X_train[idx].to(config.device, non_blocking=True)
            targets = y_train[idx].to(config.device, non_blocking=True)

            mask = create_random_mask(x.size(0), config.num_features,
                                      (config.probe_min_observed, config.probe_max_observed), config.device)

            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                z = encoder(x, mask)

            logits = probe(z)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()

            correct += (logits.argmax(1) == targets).sum().item()
            total += targets.size(0)

        train_acc = 100.0 * correct / total
        scheduler.step()

        probe.eval()
        val_correct, val_total = 0, 0

        with torch.no_grad():
            for i in range(0, n_val, config.batch_size):
                x = X_val[i:i + config.batch_size].to(config.device, non_blocking=True)
                targets = y_val[i:i + config.batch_size].to(config.device, non_blocking=True)
                mask = create_random_mask(x.size(0), config.num_features,
                                          (config.probe_min_observed, config.probe_max_observed), config.device)
                z = encoder(x, mask)
                logits = probe(z)
                val_correct += (logits.argmax(1) == targets).sum().item()
                val_total += targets.size(0)

        val_acc = 100.0 * val_correct / val_total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(probe.state_dict(), f'{checkpoint_dir}/best_probe_model.pt')

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{config.probe_epochs}] - Train: {train_acc:.2f}%, Val: {val_acc:.2f}%")

    probe.load_state_dict(torch.load(f'{checkpoint_dir}/best_probe_model.pt', weights_only=True))
    return best_val_acc


def evaluate(encoder, probe, X_test, y_test, config,
             feature_counts=[5, 10, 20, 30, 50, 75, 100, 125, 150, 175, 196]):
    """Measure classification accuracy at fixed random feature budgets.

    Returns
    -------
    list of tuple of (int, float)
        Observed feature count and test accuracy in percent.
    """
    print("\n" + "="*50)
    print("Test Set Evaluation")
    print("="*50)

    encoder.eval()
    probe.eval()
    results = []
    n_test = len(X_test)

    with torch.no_grad():
        for num_obs in feature_counts:
            correct, total = 0, 0

            for i in range(0, n_test, config.batch_size):
                x = X_test[i:i + config.batch_size].to(config.device, non_blocking=True)
                targets = y_test[i:i + config.batch_size].to(config.device, non_blocking=True)
                mask = create_random_mask(x.size(0), config.num_features, num_obs, config.device)
                z = encoder(x, mask)
                logits = probe(z)
                correct += (logits.argmax(1) == targets).sum().item()
                total += targets.size(0)

            acc = 100.0 * correct / total
            results.append((num_obs, acc))
            print(f"  {num_obs:3d} features -> {acc:.2f}%")

    return results


def visualize(model, X_test, y_test, config, num_images=6, num_observed=20, *, output_path="masked_reconstruction.png"):
    """Save original, masked and reconstructed image panels."""
    import matplotlib.pyplot as plt

    model.eval()
    x = X_test[:num_images].to(config.device)
    labels = y_test[:num_images]
    mask = create_random_mask(num_images, config.num_features, num_observed, config.device)

    with torch.no_grad():
        x_recon, _ = model(x, mask)

    s = config.img_size
    orig = x.view(-1, s, s).cpu().numpy()
    masked = (x * mask).view(-1, s, s).cpu().numpy()
    recon = x_recon.view(-1, s, s).cpu().numpy()
    mask_vis = mask.view(-1, s, s).cpu().numpy()

    fig, axes = plt.subplots(4, num_images, figsize=(num_images * 2, 8))
    for i in range(num_images):
        axes[0, i].imshow(orig[i], cmap='gray'); axes[0, i].axis('off'); axes[0, i].set_title(f'{labels[i].item()}')
        axes[1, i].imshow(mask_vis[i], cmap='gray'); axes[1, i].axis('off')
        axes[2, i].imshow(masked[i], cmap='gray'); axes[2, i].axis('off')
        axes[3, i].imshow(recon[i], cmap='gray'); axes[3, i].axis('off')

    axes[0, 0].set_ylabel('Original')
    axes[1, 0].set_ylabel(f'Mask ({num_observed})')
    axes[2, 0].set_ylabel('Observed')
    axes[3, 0].set_ylabel('Reconstructed')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"\nSaved: {output_path}")


def plot_accuracy(results, *, output_path="accuracy_vs_features.png"):
    """Plot accuracy curve."""
    import matplotlib.pyplot as plt

    features, accs = zip(*results)
    plt.figure(figsize=(10, 6))
    plt.plot(features, accs, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of Observed Features')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Accuracy vs Feature Budget')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def run(config, dataset_name, seed, *, num_test=None, plot_dir=None):
    """Train the image backbone and probe, then save evaluation plots."""
    checkpoint_dir = f"checkpoints/{dataset_name}/seed_{seed}"
    print(f"Device: {config.device}")
    print(f"Mixed Precision: {config.use_amp and config.device.type == 'cuda'}")
    print(f"Features: {config.num_features}")

    if os.path.exists(f"data/{dataset_name}/X_train.pt"):
        print("\nLoading cached tensors...")
        X_train, y_train, X_val, y_val, X_test, y_test = load_tensors(dataset_name)
    else:
        from benchmarks.create_data.image_tensors import prepare_image_tensors

        print("\nCreating tensors...")
        X_train, y_train, X_val, y_val, X_test, y_test = prepare_image_tensors(config, dataset_name, num_test=num_test)

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    model = MaskedAutoencoder(config.num_features, config.hidden_dim, config.latent_dim).to(config.device)
    probe = LinearProbe(config.latent_dim).to(config.device)
    print(f"\nAE params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Probe params: {sum(p.numel() for p in probe.parameters()):,}")

    start = time.time()

    best_val_loss = train_autoencoder(
        model, X_train, y_train, X_val, y_val, config, checkpoint_dir=checkpoint_dir
    )

    best_val_acc = train_probe(model.encoder, probe, X_train, y_train, X_val, y_val, config, checkpoint_dir=checkpoint_dir)

    train_time = time.time() - start

    results = evaluate(model.encoder, probe, X_test, y_test, config)

    reconstruction_path = "masked_reconstruction.png" if plot_dir is None else f"{plot_dir}/masked_reconstruction.png"
    accuracy_path = "accuracy_vs_features.png" if plot_dir is None else f"{plot_dir}/accuracy_vs_features.png"
    visualize(model, X_test, y_test, config, num_observed=20, output_path=reconstruction_path)
    plot_accuracy(results, output_path=accuracy_path)

    print("\n" + "="*50)
    print("Summary")
    print("="*50)
    print(f"Training time: {train_time:.1f}s")
    print(f"Best val loss (AE): {best_val_loss:.6f}")
    print(f"Best val acc (probe): {best_val_acc:.2f}%")
    print(f"Test acc (all features): {results[-1][1]:.2f}%")
