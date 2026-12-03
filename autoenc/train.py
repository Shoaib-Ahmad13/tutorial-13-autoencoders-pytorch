"""Training loops for the denoising / deep autoencoders, the VAE and the helper classifier."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from autoenc.data import add_noise
from autoenc.models import VAE, vae_loss
from autoenc.utils import set_seed


@dataclass
class AEConfig:
    epochs: int = 10
    batch_size: int = 128
    lr: float = 1e-3
    noise_factor: float = 0.5  # 0 -> plain (non-denoising) autoencoder
    fresh_noise: bool = False  # False: noise added ONCE before training (handout); True: new noise every batch
    loss: str = "bce"  # "bce" (handout) or "mse"
    seed: int = 42


@dataclass
class History:
    loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _loss_fn(name: str):
    return nn.BCELoss() if name == "bce" else nn.MSELoss()


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch_size: int = 1000) -> torch.Tensor:
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        out = model(X[i : i + batch_size])
        outs.append(out[0] if isinstance(out, tuple) else out)
    return torch.cat(outs)


def train_autoencoder(model: nn.Module, X_train: torch.Tensor, X_val: torch.Tensor, cfg: AEConfig,
                      verbose: bool = True) -> History:
    """Train ``model`` to map noisy images to the clean originals (Keras ``fit(x_noisy, x_clean)``)."""
    set_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    loss_fn = _loss_fn(cfg.loss)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    # Handout: noisy copies are made once, before training. Validation noise is always fixed.
    X_noisy_fixed = add_noise(X_train, cfg.noise_factor, g) if cfg.noise_factor and not cfg.fresh_noise else None
    X_val_noisy = add_noise(X_val, cfg.noise_factor, torch.Generator().manual_seed(123)) if cfg.noise_factor else X_val
    hist = History()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(X_train), generator=g)
        tot = 0.0
        for i in range(0, len(X_train), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            clean = X_train[idx]
            if not cfg.noise_factor:
                noisy = clean
            elif cfg.fresh_noise:
                noisy = add_noise(clean, cfg.noise_factor, g)
            else:
                noisy = X_noisy_fixed[idx]
            loss = loss_fn(model(noisy), clean)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        val = loss_fn(predict(model, X_val_noisy), X_val).item()
        hist.loss.append(tot / len(X_train)); hist.val_loss.append(val)
        hist.epoch_time.append(time.perf_counter() - t0)
        if verbose:
            print(f"Epoch {epoch}/{cfg.epochs} - {hist.epoch_time[-1]:.0f}s - loss: {hist.loss[-1]:.4f} - val_loss: {val:.4f}",
                  flush=True)
    return hist


@dataclass
class VAEConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    beta: float = 1.0
    seed: int = 42


def train_vae(model: VAE, X_train: torch.Tensor, X_val: torch.Tensor, cfg: VAEConfig, verbose: bool = True) -> History:
    set_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    hist = History(extra={"reconstruction": [], "kl": [], "val_reconstruction": [], "val_kl": []})
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(X_train), generator=g)
        tot = rec_t = kl_t = 0.0
        for i in range(0, len(X_train), cfg.batch_size):
            x = X_train[perm[i : i + cfg.batch_size]]
            recon, mu, logvar = model(x)
            loss, rec, kl = vae_loss(recon, x, mu, logvar, cfg.beta)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x); rec_t += rec.item() * len(x); kl_t += kl.item() * len(x)
        model.eval()
        with torch.no_grad():
            recon, mu, logvar = model(X_val)
            vl, vr, vk = vae_loss(recon, X_val, mu, logvar, cfg.beta)
        n = len(X_train)
        hist.loss.append(tot / n); hist.val_loss.append(vl.item())
        hist.extra["reconstruction"].append(rec_t / n); hist.extra["kl"].append(kl_t / n)
        hist.extra["val_reconstruction"].append(vr.item()); hist.extra["val_kl"].append(vk.item())
        hist.epoch_time.append(time.perf_counter() - t0)
        if verbose:
            print(f"Epoch {epoch}/{cfg.epochs} - {hist.epoch_time[-1]:.0f}s - loss: {hist.loss[-1]:.2f} "
                  f"(recon {rec_t / n:.2f} + KL {kl_t / n:.2f}) - val_loss: {vl.item():.2f}", flush=True)
    return hist


def train_classifier(model: nn.Module, X, y, X_val, y_val, epochs: int = 3, seed: int = 0, verbose: bool = True) -> float:
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 128):
            idx = perm[i : i + 128]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        acc = accuracy(model, X_val, y_val)
        if verbose:
            print(f"classifier epoch {epoch + 1}: val accuracy {acc:.4f}", flush=True)
    return acc


@torch.no_grad()
def accuracy(model: nn.Module, X, y) -> float:
    return (predict(model, X).argmax(1) == y).float().mean().item()
