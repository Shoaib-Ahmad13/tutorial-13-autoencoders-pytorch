# Tutorial 13 — Denoising, Deep and Variational Autoencoders (PyTorch)

Autoencoders on **MNIST**, implemented in **PyTorch** (the handout uses TensorFlow/Keras):

1. **Convolutional denoising autoencoder** — the handout's model, trained to turn noisy digits back into clean ones.
2. **Task 1: deep (fully connected) autoencoder** — as a denoiser and as a compressor with different code sizes.
3. **Task 2: variational autoencoder (VAE)** — a generative model with a smooth latent space.

![Denoising results](results/figures/dae_comparison.png)

| | Result on the 10,000 test images |
|---|---|
| Noisy input (noise factor 0.5) | PSNR 9.4 dB, SSIM 0.21, digit classifier accuracy **46.5 %** |
| **Denoising autoencoder (handout)** | PSNR **19.9 dB**, SSIM **0.89**, classifier accuracy **96.1 %** (clean digits: 98.8 %) |
| Deep (fully connected) denoiser | PSNR 18.4 dB, classifier 94.5 %, with 15× more parameters |
| VAE | generates new digits from random noise; smooth interpolation between digits |

**Objectives covered:** architecture of denoising autoencoders · implementation · visualising the results; deep AE and VAE tasks.

---

## Repository structure

```
tutorial-13-autoencoders-pytorch/
├── autoenc/                            # Python package
│   ├── data.py                         # MNIST loading, Gaussian and salt-and-pepper noise
│   ├── models.py                       # ConvDenoisingAE, DeepAE, VAE (+ loss), MNIST classifier
│   ├── train.py                        # training loops (fixed or fresh noise, VAE, classifier)
│   ├── metrics.py                      # MSE, PSNR, SSIM
│   ├── plotting.py                     # image rows, losses, latent space, manifold
│   └── utils.py
├── scripts/
│   ├── run_denoising_autoencoder.py    # handout model + evaluation
│   ├── run_deep_autoencoder.py         # task 1
│   └── run_variational_autoencoder.py  # task 2
├── notebooks/
│   └── Tutorial_13_Autoencoders_PyTorch.ipynb   # walkthrough with outputs and explanations
├── results/
│   ├── models/                         # trained weights (all models, 33 MB)
│   ├── figures/                        # all plots
│   └── *.json                          # training histories and metrics
├── tests/test_autoencoders.py
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Shoaib-Ahmad13/tutorial-13-autoencoders-pytorch.git
cd tutorial-13-autoencoders-pytorch
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/run_denoising_autoencoder.py      # reuses the saved weights; add --retrain to train (~15 min on CPU)
python scripts/run_deep_autoencoder.py           # ~10 min with --retrain
python scripts/run_variational_autoencoder.py    # ~6 min with --retrain
pytest -q
```

MNIST is downloaded automatically on the first run. The notebook loads the trained weights (open it from inside `notebooks/`).

---

## What is an autoencoder?

```
input x ──► ENCODER ──► code z (bottleneck) ──► DECODER ──► reconstruction x̂      loss = difference(x̂, target)
```

The bottleneck forces the network to keep only the essential structure of the data.

| Type | Input → target | Use |
|---|---|---|
| Denoising AE | noisy image → clean image | noise removal, robust features |
| Deep AE | image → same image, through several dense layers | compression, dimensionality reduction |
| Variational AE | image → same image; code is a distribution regularised towards N(0, I) | generating new data, smooth latent space |

---

## 1. Denoising autoencoder (handout)

**Data:** MNIST scaled to [0, 1], shape `(N, 1, 28, 28)`; 55,000 training / 5,000 validation / 10,000 test images.
**Noise:** `clip(x + 0.5 · N(0, 1), 0, 1)` (the handout's `add_noise`).

**Model** — identical to the Keras model (74,497 parameters):

| Part | Layers | Shape |
|---|---|---|
| Encoder | Conv(32, 3×3, ReLU) → MaxPool → Conv(64, 3×3, ReLU) → MaxPool | 28×28×1 → 7×7×64 |
| Decoder | Conv(64, 3×3, ReLU) → UpSample → Conv(32, 3×3, ReLU) → UpSample → Conv(1, 3×3, sigmoid) | 7×7×64 → 28×28×1 |

Binary cross-entropy, Adam, 10 epochs, batch 128 (final validation loss 0.098).

### Evaluation

Besides looking at the images, the results are measured with **PSNR** (dB) and **SSIM** (0–1) against the clean originals, and with a small
**CNN digit classifier trained on clean images** (98.8 % test accuracy): if the denoised digits are readable, its accuracy should recover.

| Test images | PSNR (dB) | SSIM | Classifier accuracy |
|---|---:|---:|---:|
| Noisy input | 9.38 | 0.211 | 46.5 % |
| **DAE — handout (noise added once)** | **19.90** | **0.890** | **96.1 %** |
| DAE — fresh noise every batch | 20.00 | 0.895 | 96.0 % |
| Clean original | ∞ | 1.000 | 98.8 % |

**Fixed vs fresh noise.** The handout adds the noise once, so the model sees the same corrupted image every epoch. Drawing new noise for every
batch (a form of data augmentation) gives only a tiny improvement after 10 epochs. Training and validation losses are equal in both runs,
so the handout model has not yet overfitted its fixed noise; this would matter more with longer training or less data.

![Losses](results/figures/dae_losses.png)

### Robustness (model trained only on noise factor 0.5)

| Noise factor | 0.1 | 0.3 | **0.5** | 0.7 | 0.9 |
|---|---:|---:|---:|---:|---:|
| PSNR noisy → denoised (dB) | 22.7 → 23.7 | 13.3 → 22.4 | 9.4 → 20.0 | 7.4 → 17.1 | 6.4 → 14.6 |
| Classifier noisy → denoised | 98.7 → 97.6 % | 93.2 → 97.5 % | 46.5 → 96.5 % | 24.0 → 91.1 % | 18.2 → 75.4 % |

**Salt-and-pepper noise** (20 % of pixels set to black/white, a type never seen in training): PSNR 10.2 → 21.4 dB, classifier 65.7 → 96.9 %.

![Other noise](results/figures/dae_other_noise.png)

- The denoiser **generalises to stronger noise** and even to a **different kind of noise**: it has learned what a clean digit looks like.
- With **very light noise** it slightly lowers accuracy (98.7 → 97.6 %): reconstructions are smoother than the originals, so some detail is lost.

---

## 2. Task — Deep autoencoder

Fully connected: `784 → 512 → 256 → 128 → code → 128 → 256 → 512 → 784`, ReLU, sigmoid output, Adam, 20 epochs.

### As a denoiser (code size 32, fresh noise)

| Model | Parameters | Code size | PSNR | SSIM | Classifier |
|---|---:|---:|---:|---:|---:|
| Deep (fully connected) DAE | 1,141,296 | 32 | 18.39 dB | 0.844 | 94.5 % |
| **Convolutional DAE** | **74,497** | 7×7×64 | **20.00 dB** | **0.895** | **96.0 %** |

![Deep vs conv](results/figures/deep_vs_conv_denoising.png)

The convolutional model wins with **15× fewer parameters**: convolutions reuse the same small filters everywhere and keep the 2-D layout of
the image, while the dense network learns every pixel relationship separately.

### As a compressor (no noise, different code sizes)

| Code size | Compression | PSNR | SSIM | Classifier on reconstructions |
|---:|---:|---:|---:|---:|
| 2 | 392× | 15.27 dB | 0.693 | 82.3 % |
| 8 | 98× | 19.44 dB | 0.868 | 95.8 % |
| **32** | 24.5× | **22.03 dB** | **0.934** | **97.5 %** |
| 64 | 12.3× | 22.03 dB | 0.934 | 97.6 % |

![Code sizes](results/figures/deep_ae_code_sizes.png)

About **32 numbers are enough** to describe an MNIST digit for this network; 64 brings nothing more. Even with 2 numbers, 82 % of the
reconstructions are still recognised.

---

## 3. Task — Variational autoencoder

Encoder `784 → 512 → 256 → (μ, log σ²)`, sampling **z = μ + σ·ε** (reparameterisation trick), decoder `z → 256 → 512 → 784`.

**Loss = reconstruction (BCE) + KL(N(μ, σ²) ‖ N(0, I))**. The KL term pulls every image's code distribution towards a standard normal,
so the latent space becomes compact and continuous and any random point decodes to a plausible digit. 30 epochs, Adam 1e-3.

| Latent size | Loss = reconstruction + KL (per image) | PSNR | Classifier on reconstructions |
|---:|---|---:|---:|
| 2 | 137.7 = 130.6 + 7.0 | 15.19 dB | 80.3 % |
| 16 | 95.9 = 75.9 + 19.9 | 20.36 dB | 96.5 % |

| Plain AE — 2-D codes | VAE — 2-D latent space | VAE — decoded grid (manifold) |
|---|---|---|
| ![](results/figures/deep_ae_latent_2d.png) | ![](results/figures/vae_latent_2d.png) | ![](results/figures/vae_manifold.png) |

- The plain autoencoder's codes spread over about −40 … +20 with long arms and gaps. The VAE's codes fill a compact region of about −4 … +4
  with neighbouring digit clusters, and the decoded grid morphs smoothly between digits.

![Samples](results/figures/vae_samples.png)

![Generation](results/figures/vae_vs_ae_generation.png)

- **Generation:** random points z ~ N(0, I) decoded by the VAE give varied, realistic digits. The same points decoded by the plain autoencoder
  mostly give blurry 2s and 8s, because its codes were never made to follow N(0, I). Mean classifier confidence on generated images:
  VAE 0.89, plain AE 0.81 (real digits 0.98).

![Interpolation](results/figures/vae_interpolation.png)

- **Interpolation:** moving in a straight line between two digits' codes gives a smooth morph (7 → 3 → 2, 0 → 9 → 4): every point in between is
  a plausible digit.

---

## Conclusions

- A **denoising autoencoder** learns what clean data looks like and maps corrupted inputs back onto it. The handout model restores noisy digits
  from 46.5 % to 96.1 % classifier accuracy and also handles stronger and different noise.
- **Convolutional** autoencoders outperform **fully connected (deep)** ones on images with far fewer parameters; about 32 numbers suffice to
  encode an MNIST digit.
- **Plain autoencoders compress but cannot generate**, because their code space is irregular. **VAEs** regularise the latent space with the KL
  term, trading some sharpness for the ability to sample new images and interpolate smoothly.

## Reproducibility

Trained on CPU with Python 3.13, PyTorch 2.x and seed 42. Results can differ slightly with other versions or on a GPU.
