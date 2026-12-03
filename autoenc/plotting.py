"""Figures: image rows, loss curves, latent space, manifold and interpolation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def _save(fig, path: Path | None):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


def show_rows(rows: dict[str, torch.Tensor], n: int = 10, title: str = "", path: Path | None = None):
    """One row of images per entry (e.g. noisy / denoised / original) — the handout's visualisation."""
    fig, axes = plt.subplots(len(rows), n, figsize=(1.6 * n, 1.75 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (label, imgs) in enumerate(rows.items()):
        for i in range(n):
            ax = axes[r, i]
            ax.imshow(imgs[i].reshape(28, 28).numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_ylabel(label, fontsize=10, rotation=0, ha="right", va="center")
    if title:
        fig.suptitle(title, fontsize=13)
    return _save(fig, path)


def plot_losses(curves: dict[str, list[float]], title: str, ylabel: str = "Loss", path: Path | None = None):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, v in curves.items():
        ax.plot(np.arange(1, len(v) + 1), v, marker="o", ms=3, label=label,
                linestyle="--" if "val" in label.lower() else "-")
    ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    return _save(fig, path)


def plot_latent_scatter(z: np.ndarray, y: np.ndarray, title: str, path: Path | None = None):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sc = ax.scatter(z[:, 0], z[:, 1], c=y, cmap="tab10", s=3, alpha=0.6)
    cb = fig.colorbar(sc, ax=ax, ticks=range(10)); cb.set_label("digit")
    ax.set(title=title, xlabel="dimension 1", ylabel="dimension 2")
    return _save(fig, path)


def plot_manifold(decode, n: int = 15, span: float = 2.5, title: str = "", path: Path | None = None):
    """Decode a regular grid of points in a 2-D latent space."""
    grid = np.linspace(-span, span, n)
    canvas = np.zeros((28 * n, 28 * n))
    with torch.no_grad():
        for i, yv in enumerate(grid[::-1]):
            for j, xv in enumerate(grid):
                img = decode(torch.tensor([[xv, yv]], dtype=torch.float32))
                canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = img.reshape(28, 28).numpy()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(canvas, cmap="gray", extent=[-span, span, -span, span])
    ax.set(xlabel="z[0]", ylabel="z[1]", title=title)
    return _save(fig, path)
