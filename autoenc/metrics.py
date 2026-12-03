"""Image-quality metrics comparing a reconstruction with the clean original.

* MSE  — mean squared error per pixel (lower is better)
* PSNR — peak signal-to-noise ratio in dB, 10·log10(1 / MSE) for images in [0, 1] (higher is better)
* SSIM — structural similarity (0–1, higher is better), computed with an 11x11 Gaussian window (σ = 1.5)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.mse_loss(a, b).item()


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    per_image = ((a - b) ** 2).flatten(1).mean(1).clamp(min=1e-10)
    return (10 * torch.log10(1.0 / per_image)).mean().item()


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    w = _gaussian_window()
    c1, c2 = 0.01**2, 0.03**2
    mu_a, mu_b = F.conv2d(a, w, padding=5), F.conv2d(b, w, padding=5)
    var_a = F.conv2d(a * a, w, padding=5) - mu_a**2
    var_b = F.conv2d(b * b, w, padding=5) - mu_b**2
    cov = F.conv2d(a * b, w, padding=5) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return s.mean().item()


def image_metrics(output: torch.Tensor, clean: torch.Tensor) -> dict:
    return {"mse": mse(output, clean), "psnr": psnr(output, clean), "ssim": ssim(output, clean)}
