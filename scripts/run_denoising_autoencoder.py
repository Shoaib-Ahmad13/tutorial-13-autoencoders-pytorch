"""Tutorial 13 — convolutional denoising autoencoder (handout) + evaluation.

1. Handout model and settings: noise factor 0.5 added ONCE, BCE loss, Adam, 10 epochs, batch 128.
2. Same model with FRESH noise for every batch (an improvement: the network never sees the same noisy image twice).
3. Evaluation on the test set: MSE / PSNR / SSIM, other noise levels and salt-and-pepper noise, and whether a digit
   classifier trained on clean images can read the denoised images.

Usage:
    python scripts/run_denoising_autoencoder.py            # reuses saved weights if present
    python scripts/run_denoising_autoencoder.py --retrain
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from autoenc import (AEConfig, ConvDenoisingAE, MNISTClassifier, add_noise, add_salt_and_pepper,  # noqa: E402
                     count_parameters, image_metrics, load_mnist, predict, train_autoencoder)
from autoenc.plotting import plot_losses, show_rows  # noqa: E402
from autoenc.train import accuracy, train_classifier  # noqa: E402
from autoenc.utils import FIGURES_DIR, MODELS_DIR, RESULTS_DIR, ensure_dirs, load_json, save_json  # noqa: E402

RUNS = {"dae_handout": AEConfig(epochs=10, noise_factor=0.5, fresh_noise=False),
        "dae_fresh_noise": AEConfig(epochs=10, noise_factor=0.5, fresh_noise=True)}


def get_model(name, cfg, data, retrain):
    model, wpath, hpath = ConvDenoisingAE(), MODELS_DIR / f"{name}.pt", RESULTS_DIR / f"{name}_history.json"
    if wpath.exists() and hpath.exists() and not retrain:
        model.load_state_dict(torch.load(wpath, weights_only=True))
        return model, load_json(hpath)
    print(f"\n=== training {name}: {cfg} ===")
    hist = train_autoencoder(model, data.X_train, data.X_val, cfg)
    torch.save(model.state_dict(), wpath)
    save_json(hist.to_dict(), hpath)
    return model, hist.to_dict()


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--retrain", action="store_true"); retrain = p.parse_args().retrain
    ensure_dirs()
    data = load_mnist()
    print(f"Train {tuple(data.X_train.shape)} | val {tuple(data.X_val.shape)} | test {tuple(data.X_test.shape)}")
    print(f"ConvDenoisingAE parameters: {count_parameters(ConvDenoisingAE()):,}")

    models, hists = {}, {}
    for name, cfg in RUNS.items():
        models[name], hists[name] = get_model(name, cfg, data, retrain)

    # Classifier trained on CLEAN digits (used to judge whether denoised digits are readable)
    clf, cpath = MNISTClassifier(), MODELS_DIR / "mnist_classifier.pt"
    if cpath.exists() and not retrain:
        clf.load_state_dict(torch.load(cpath, weights_only=True))
    else:
        train_classifier(clf, data.X_train, data.y_train, data.X_val, data.y_val, epochs=3)
        torch.save(clf.state_dict(), cpath)

    X_test_noisy = add_noise(data.X_test, 0.5, torch.Generator().manual_seed(2024))
    res = {"parameters": count_parameters(ConvDenoisingAE()), "test_noise_factor": 0.5}
    res["noisy_input"] = image_metrics(X_test_noisy, data.X_test)
    res["classifier_accuracy"] = {"clean": accuracy(clf, data.X_test, data.y_test),
                                  "noisy": accuracy(clf, X_test_noisy, data.y_test)}
    outputs = {}
    for name, m in models.items():
        out = predict(m, X_test_noisy)
        outputs[name] = out
        res[name] = {**image_metrics(out, data.X_test), "final_train_loss": hists[name]["loss"][-1],
                     "final_val_loss": hists[name]["val_loss"][-1], "mean_epoch_time_s": sum(hists[name]["epoch_time"]) / len(hists[name]["epoch_time"])}
        res["classifier_accuracy"][name] = accuracy(clf, out, data.y_test)
        print(f"{name}: {res[name]}  | classifier accuracy on output {res['classifier_accuracy'][name]:.4f}")
    print("noisy input:", res["noisy_input"], "| classifier accuracy", res["classifier_accuracy"])

    # Robustness: other noise levels and a different noise type (model trained only on factor 0.5)
    best = models["dae_fresh_noise"]
    res["noise_levels"] = []
    for nf in [0.1, 0.3, 0.5, 0.7, 0.9]:
        noisy = add_noise(data.X_test, nf, torch.Generator().manual_seed(7))
        out = predict(best, noisy)
        res["noise_levels"].append({"noise_factor": nf, "noisy_psnr": image_metrics(noisy, data.X_test)["psnr"],
                                    "denoised_psnr": image_metrics(out, data.X_test)["psnr"],
                                    "noisy_acc": accuracy(clf, noisy, data.y_test), "denoised_acc": accuracy(clf, out, data.y_test)})
    sp = add_salt_and_pepper(data.X_test, 0.2, torch.Generator().manual_seed(7))
    sp_out = predict(best, sp)
    res["salt_and_pepper_0.2"] = {"noisy": image_metrics(sp, data.X_test), "denoised": image_metrics(sp_out, data.X_test),
                                  "noisy_acc": accuracy(clf, sp, data.y_test), "denoised_acc": accuracy(clf, sp_out, data.y_test)}
    for r in res["noise_levels"]:
        print(r)
    print("salt & pepper:", res["salt_and_pepper_0.2"])
    save_json(res, RESULTS_DIR / "dae_results.json")

    # Figures
    show_rows({"noisy": X_test_noisy, "denoised": outputs["dae_handout"]}, 10,
              "Denoising autoencoder (handout) — noisy input vs reconstruction", FIGURES_DIR / "dae_handout_results.png")
    show_rows({"noisy input": X_test_noisy, "handout\n(fixed noise)": outputs["dae_handout"],
               "fresh noise\nper batch": outputs["dae_fresh_noise"], "original": data.X_test}, 10,
              "Denoising autoencoder on test images (noise factor 0.5)", FIGURES_DIR / "dae_comparison.png")
    plot_losses({"handout (fixed noise) — train": hists["dae_handout"]["loss"],
                 "handout (fixed noise) — val": hists["dae_handout"]["val_loss"],
                 "fresh noise — train": hists["dae_fresh_noise"]["loss"],
                 "fresh noise — val": hists["dae_fresh_noise"]["val_loss"]},
                "Denoising autoencoder — binary cross-entropy", path=FIGURES_DIR / "dae_losses.png")
    fig, axes = plt.subplots(2, 1, figsize=(7, 7))
    lv = res["noise_levels"]
    axes[0].plot([r["noise_factor"] for r in lv], [r["noisy_psnr"] for r in lv], "o-", label="noisy input")
    axes[0].plot([r["noise_factor"] for r in lv], [r["denoised_psnr"] for r in lv], "o-", label="denoised")
    axes[0].axvline(0.5, color="grey", ls="--", lw=1, label="training noise level")
    axes[0].set(ylabel="PSNR (dB)", title="Denoising at different noise levels (trained on 0.5)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot([r["noise_factor"] for r in lv], [r["noisy_acc"] for r in lv], "o-", label="classifier on noisy input")
    axes[1].plot([r["noise_factor"] for r in lv], [r["denoised_acc"] for r in lv], "o-", label="classifier on denoised")
    axes[1].axvline(0.5, color="grey", ls="--", lw=1)
    axes[1].set(xlabel="noise factor", ylabel="accuracy", ylim=(0, 1.02)); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "dae_noise_levels.png", dpi=110)
    grid = {}
    for nf in [0.3, 0.7, 0.9]:
        noisy = add_noise(data.X_test, nf, torch.Generator().manual_seed(7))
        grid[f"noise {nf}"] = noisy
        grid[f"denoised ({nf})"] = predict(best, noisy[:10])
    grid["salt & pepper"] = sp
    grid["denoised (s&p)"] = sp_out
    show_rows(grid, 10, "Fresh-noise DAE on other noise levels and salt-and-pepper noise", FIGURES_DIR / "dae_other_noise.png")


if __name__ == "__main__":
    main()
