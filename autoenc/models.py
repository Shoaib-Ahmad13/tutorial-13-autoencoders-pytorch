"""Autoencoder models.

ConvDenoisingAE  — the handout's convolutional denoising autoencoder (74,497 parameters, identical to the Keras model):
    encoder: Conv(32, 3x3, relu) → MaxPool 2 → Conv(64, 3x3, relu) → MaxPool 2          28x28x1 → 7x7x64
    decoder: Conv(64, 3x3, relu) → UpSample 2 → Conv(32, 3x3, relu) → UpSample 2 → Conv(1, 3x3, sigmoid)

DeepAE           — task 1: a deep, fully connected autoencoder
    784 → 512 → 256 → 128 → code → 128 → 256 → 512 → 784 (ReLU, sigmoid output)

VAE              — task 2: variational autoencoder
    encoder 784 → 512 → 256 → (μ, log σ²); z = μ + σ·ε (reparameterisation trick); decoder z → 256 → 512 → 784
    loss = reconstruction (binary cross-entropy) + KL(q(z|x) ‖ N(0, I))
"""

from __future__ import annotations

import torch
from torch import nn


class ConvDenoisingAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 28x28x32 → 14x14x32
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14x14x64 → 7x7x64 (latent)
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2),  # → 14x14x64
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2),  # → 28x28x32
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid(),  # → 28x28x1 in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def _mlp(sizes: list[int], last_activation: nn.Module | None) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    if last_activation is not None:
        layers.append(last_activation)
    return nn.Sequential(*layers)


class DeepAE(nn.Module):
    def __init__(self, hidden: tuple[int, ...] = (512, 256, 128), code_dim: int = 32) -> None:
        super().__init__()
        self.code_dim = code_dim
        self.encoder = nn.Sequential(nn.Flatten(), _mlp([784, *hidden, code_dim], None))
        self.decoder = _mlp([code_dim, *reversed(hidden), 784], nn.Sigmoid())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x)).view(-1, 1, 28, 28)


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 2, hidden: tuple[int, ...] = (512, 256)) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(nn.Flatten(), _mlp([784, *hidden], nn.ReLU()))
        self.mu = nn.Linear(hidden[-1], latent_dim)
        self.logvar = nn.Linear(hidden[-1], latent_dim)
        self.decoder = _mlp([latent_dim, *reversed(hidden), 784], nn.Sigmoid())

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """z = μ + σ·ε with ε ~ N(0, I): sampling becomes differentiable with respect to μ and σ."""
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).view(-1, 1, 28, 28)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu
        return self.decode(z), mu, logvar

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Generate new digits by decoding random points from the prior N(0, I)."""
        self.eval()
        return self.decode(torch.randn(n, self.latent_dim, generator=generator))


def vae_loss(recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1.0):
    """Negative ELBO per image: BCE summed over pixels + β · KL divergence to N(0, I) (closed form)."""
    rec = nn.functional.binary_cross_entropy(recon, x, reduction="sum") / len(x)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / len(x)
    return rec + beta * kl, rec, kl


class MNISTClassifier(nn.Module):
    """Small CNN trained on clean digits, used to check whether denoised images are recognisable again."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
