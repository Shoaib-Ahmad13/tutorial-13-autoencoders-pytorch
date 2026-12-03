"""Sanity tests. Run with:  pytest -q   (no dataset needed)"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autoenc import (VAE, AEConfig, ConvDenoisingAE, DeepAE, VAEConfig, add_noise, add_salt_and_pepper,  # noqa: E402
                     count_parameters, image_metrics, train_autoencoder, train_vae, vae_loss)


def test_conv_dae_matches_keras_parameter_count_and_shapes():
    model = ConvDenoisingAE()
    assert count_parameters(model) == 74_497  # 320 + 18,496 + 36,928 + 18,464 + 289 (Keras summary)
    out = model(torch.rand(4, 1, 28, 28))
    assert out.shape == (4, 1, 28, 28) and out.min() >= 0 and out.max() <= 1
    assert model.encoder(torch.rand(1, 1, 28, 28)).shape == (1, 64, 7, 7)


def test_noise_functions_stay_in_range():
    x = torch.rand(8, 1, 28, 28)
    for noisy in (add_noise(x, 0.5), add_salt_and_pepper(x, 0.2)):
        assert noisy.shape == x.shape and noisy.min() >= 0 and noisy.max() <= 1 and not torch.equal(noisy, x)


def test_metrics():
    x = torch.rand(4, 1, 28, 28)
    m = image_metrics(x, x)
    assert m["mse"] == 0 and m["psnr"] > 90 and abs(m["ssim"] - 1) < 1e-4
    assert image_metrics(add_noise(x, 0.5), x)["psnr"] < 20


def test_deep_ae_and_vae_shapes():
    ae = DeepAE(code_dim=8)
    assert ae(torch.rand(3, 1, 28, 28)).shape == (3, 1, 28, 28) and ae.encode(torch.rand(3, 1, 28, 28)).shape == (3, 8)
    vae = VAE(latent_dim=2)
    recon, mu, logvar = vae(torch.rand(3, 1, 28, 28))
    assert recon.shape == (3, 1, 28, 28) and mu.shape == logvar.shape == (3, 2)
    assert vae.sample(5).shape == (5, 1, 28, 28)


def test_vae_kl_is_zero_for_standard_normal():
    x = torch.rand(2, 1, 28, 28)
    _, _, kl = vae_loss(x.clamp(0.01, 0.99), x, torch.zeros(2, 4), torch.zeros(2, 4))
    assert abs(kl.item()) < 1e-6


def test_training_reduces_loss():
    torch.manual_seed(0)
    X = (torch.rand(256, 1, 28, 28) > 0.7).float()
    h = train_autoencoder(DeepAE(code_dim=16), X, X[:64], AEConfig(epochs=3, batch_size=32, noise_factor=0.3,
                                                                    fresh_noise=True), verbose=False)
    assert h.loss[-1] < h.loss[0]
    hv = train_vae(VAE(latent_dim=2), X, X[:64], VAEConfig(epochs=3, batch_size=32), verbose=False)
    assert hv.loss[-1] < hv.loss[0]
