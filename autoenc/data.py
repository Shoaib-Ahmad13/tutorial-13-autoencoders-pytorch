"""MNIST loading and noise.

Images are (N, 1, 28, 28) float tensors in [0, 1] (the channel dimension is added for the CNN, like the handout's reshape).
The last 5,000 training images form a validation set; the 10,000 test images are only used for the final evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torchvision import datasets

from autoenc.utils import DATA_DIR


@dataclass
class MNIST:
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_val: torch.Tensor
    y_val: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor


def load_mnist(n_val: int = 5000) -> MNIST:
    tr = datasets.MNIST(DATA_DIR, train=True, download=True)
    te = datasets.MNIST(DATA_DIR, train=False, download=True)
    X = tr.data.float().div(255).unsqueeze(1)  # normalise to [0, 1], add channel dimension
    Xt = te.data.float().div(255).unsqueeze(1)
    n = len(X) - n_val
    return MNIST(X[:n], tr.targets[:n], X[n:], tr.targets[n:], Xt, te.targets)


def add_noise(images: torch.Tensor, noise_factor: float = 0.5, generator: torch.Generator | None = None) -> torch.Tensor:
    """Gaussian noise ``x + noise_factor * N(0, 1)``, clipped to [0, 1] (exactly the handout's ``add_noise``)."""
    noise = torch.randn(images.shape, generator=generator)
    return (images + noise_factor * noise).clamp(0.0, 1.0)


def add_salt_and_pepper(images: torch.Tensor, amount: float = 0.2, generator: torch.Generator | None = None) -> torch.Tensor:
    """Set a random fraction of the pixels to 0 or 1 (a different kind of corruption, used to test robustness)."""
    r = torch.rand(images.shape, generator=generator)
    out = images.clone()
    out[r < amount / 2] = 0.0
    out[(r >= amount / 2) & (r < amount)] = 1.0
    return out
