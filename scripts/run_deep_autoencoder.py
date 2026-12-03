"""Task 1 — deep (fully connected) autoencoder.

a) Deep denoising AE (784-512-256-128-32-128-256-512-784), same task as the convolutional DAE, to compare the two.
b) Plain deep AE (no noise) with different code sizes (2, 8, 32, 64): how much can the image be compressed?
c) The 2-D codes of the plain AE, coloured by digit (later compared with the VAE's latent space).

Usage:
    python scripts/run_deep_autoencoder.py            # reuses saved weights if present
    python scripts/run_deep_autoencoder.py --retrain
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import torch  # noqa: E402

from autoenc import (AEConfig, ConvDenoisingAE, DeepAE, MNISTClassifier, add_noise, count_parameters,  # noqa: E402
                     image_metrics, load_mnist, predict, train_autoencoder)
from autoenc.plotting import plot_latent_scatter, plot_losses, show_rows  # noqa: E402
from autoenc.train import accuracy  # noqa: E402
from autoenc.utils import FIGURES_DIR, MODELS_DIR, RESULTS_DIR, ensure_dirs, load_json, save_json  # noqa: E402


def get(name, build, cfg, data, retrain):
    model, w, h = build(), MODELS_DIR / f"{name}.pt", RESULTS_DIR / f"{name}_history.json"
    if w.exists() and h.exists() and not retrain:
        model.load_state_dict(torch.load(w, weights_only=True))
        return model, load_json(h)
    print(f"\n=== training {name}: {count_parameters(model):,} parameters, {cfg} ===")
    hist = train_autoencoder(model, data.X_train, data.X_val, cfg)
    torch.save(model.state_dict(), w)
    save_json(hist.to_dict(), h)
    return model, hist.to_dict()


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--retrain", action="store_true"); retrain = p.parse_args().retrain
    ensure_dirs()
    data = load_mnist()
    X_test_noisy = add_noise(data.X_test, 0.5, torch.Generator().manual_seed(2024))  # same test noise as the conv DAE
    res = {}

    # a) Deep denoising autoencoder
    deep_dae, h_dae = get("deep_dae", lambda: DeepAE(code_dim=32), AEConfig(epochs=20, noise_factor=0.5, fresh_noise=True),
                          data, retrain)
    conv = ConvDenoisingAE()
    conv.load_state_dict(torch.load(MODELS_DIR / "dae_fresh_noise.pt", weights_only=True))
    clf = MNISTClassifier()
    clf.load_state_dict(torch.load(MODELS_DIR / "mnist_classifier.pt", weights_only=True))
    out_deep, out_conv = predict(deep_dae, X_test_noisy), predict(conv, X_test_noisy)
    res["denoising"] = {
        "deep_dae": {**image_metrics(out_deep, data.X_test), "parameters": count_parameters(deep_dae),
                     "code_size": 32, "classifier_accuracy": accuracy(clf, out_deep, data.y_test),
                     "mean_epoch_time_s": sum(h_dae["epoch_time"]) / len(h_dae["epoch_time"])},
        "conv_dae": {**image_metrics(out_conv, data.X_test), "parameters": count_parameters(conv),
                     "code_size": 7 * 7 * 64, "classifier_accuracy": accuracy(clf, out_conv, data.y_test)},
    }
    print("Denoising:", res["denoising"])
    show_rows({"noisy input": X_test_noisy, "deep AE\n(code 32)": out_deep, "conv DAE\n(7x7x64)": out_conv,
               "original": data.X_test}, 10, "Deep (fully connected) vs convolutional denoising autoencoder",
              FIGURES_DIR / "deep_vs_conv_denoising.png")
    plot_losses({"deep DAE — train": h_dae["loss"], "deep DAE — val": h_dae["val_loss"]},
                "Deep denoising autoencoder — BCE", path=FIGURES_DIR / "deep_dae_losses.png")

    # b) Plain deep autoencoder, different code sizes
    res["code_sizes"] = []
    rows = {"original": data.X_test}
    curves = {}
    for code in [2, 8, 32, 64]:
        m, h = get(f"deep_ae_code{code}", lambda c=code: DeepAE(code_dim=c), AEConfig(epochs=20, noise_factor=0.0), data, retrain)
        out = predict(m, data.X_test)
        r = {"code_size": code, "compression": 784 / code, **image_metrics(out, data.X_test),
             "classifier_accuracy": accuracy(clf, out, data.y_test), "parameters": count_parameters(m)}
        res["code_sizes"].append(r)
        rows[f"code {code}"] = out
        curves[f"code {code} — val"] = h["val_loss"]
        print(r)
    show_rows(rows, 10, "Deep autoencoder reconstructions with different code sizes", FIGURES_DIR / "deep_ae_code_sizes.png")
    plot_losses(curves, "Deep autoencoder — validation loss by code size", path=FIGURES_DIR / "deep_ae_code_losses.png")

    # c) 2-D codes of the plain AE
    m2 = DeepAE(code_dim=2)
    m2.load_state_dict(torch.load(MODELS_DIR / "deep_ae_code2.pt", weights_only=True))
    m2.eval()
    with torch.no_grad():
        z = m2.encode(data.X_test).numpy()
    res["code2_range"] = {"min": z.min(0).tolist(), "max": z.max(0).tolist(), "std": z.std(0).tolist()}
    plot_latent_scatter(z, data.y_test.numpy(), "Deep autoencoder — 2-D codes of the test images",
                        FIGURES_DIR / "deep_ae_latent_2d.png")
    save_json(res, RESULTS_DIR / "deep_ae_results.json")


if __name__ == "__main__":
    main()
