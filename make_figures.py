"""Generate all figures from results/results.json (real numbers only)."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import ClassicalCAE, QCAE, HybridQCAE
from data_utils import load_binary_mnist, add_gaussian_noise

with open("results/results.json") as f:
    R = json.load(f)

FIG_DIR = "figures"
tags = ["CCAE", "QCAE", "Hybrid-QCAE"]
style = {"CCAE": ("tab:gray", "-"), "QCAE": ("tab:blue", "-"), "Hybrid-QCAE": ("tab:green", "-")}

# Figure: training loss curves
plt.figure(figsize=(5.5, 3.8))
for tag in tags:
    c, ls = style[tag]
    plt.plot(R["training_curves"][tag], label=tag, color=c, linestyle=ls, linewidth=1.6)
plt.xlabel("Epoch")
plt.ylabel("Training loss (MSE)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/training_curves.png", dpi=300)
plt.close()

# Figure: SSIM and PSNR by sigma, side by side
sigmas = R["config"]["eval_sigmas"]
x = np.arange(len(sigmas))
width = 0.27
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for i, tag in enumerate(tags):
    c, _ = style[tag]
    ssim_vals = [R["results"][tag]["ssim_by_sigma"][str(s)] for s in sigmas]
    psnr_vals = [R["results"][tag]["psnr_by_sigma"][str(s)] for s in sigmas]
    axes[0].bar(x + i * width, ssim_vals, width=width, label=tag, color=c)
    axes[1].bar(x + i * width, psnr_vals, width=width, label=tag, color=c)
axes[0].set_xticks(x + width); axes[0].set_xticklabels([str(s) for s in sigmas])
axes[0].set_xlabel("Gaussian noise sigma"); axes[0].set_ylabel("Test-set SSIM")
axes[0].legend()
axes[1].set_xticks(x + width); axes[1].set_xticklabels([str(s) for s in sigmas])
axes[1].set_xlabel("Gaussian noise sigma"); axes[1].set_ylabel("Test-set PSNR (dB)")
axes[1].legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/metrics_by_sigma.png", dpi=300)
plt.close()

# Figure: qualitative denoising examples at sigma=0.5
xtr, ytr, xte, yte = load_binary_mnist(
    n_train_per_class=R["config"]["n_train_per_class"],
    n_test_per_class=R["config"]["n_test_per_class"], seed=0,
)
sigma_show = 0.5
noisy_test = add_gaussian_noise(xte, sigma_show, seed=3000 + int(sigma_show * 100))
idx = [0, 1, 2, 3]

models = {}
for tag in tags:
    hp = R["results"][tag]["hyperparameters"]
    if tag == "CCAE":
        m = ClassicalCAE(hidden_channels=hp["hidden_channels"])
    elif tag == "QCAE":
        m = QCAE(p_layers=hp["p_layers"], hidden_channels=hp["hidden_channels"])
    else:
        m = HybridQCAE(p_layers=hp["p_layers"], hidden_channels=hp["hidden_channels"])
    m.load_state_dict(torch.load(f"results/model_{tag}.pt"))
    m.eval()
    models[tag] = m

nte = torch.tensor(noisy_test[idx]).unsqueeze(1)
xte_show = xte[idx]

rows = ["Original", "Noisy"] + tags
fig, axes = plt.subplots(len(rows), len(idx), figsize=(1.15 * len(idx), 0.85 * len(rows)))
plt.subplots_adjust(hspace=0.08, wspace=0.08)
for j in range(len(idx)):
    axes[0, j].imshow(xte_show[j], cmap="gray", vmin=0, vmax=1)
    axes[1, j].imshow(noisy_test[idx][j], cmap="gray", vmin=0, vmax=1)
    for r_i, tag in enumerate(tags):
        with torch.no_grad():
            out = models[tag](nte)
        axes[2 + r_i, j].imshow(out[j, 0].numpy(), cmap="gray", vmin=0, vmax=1)
for r_i, name in enumerate(rows):
    axes[r_i, 0].set_ylabel(name, fontsize=9)
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/denoising_examples.png", dpi=300, bbox_inches="tight")
plt.close()

print("Figures written to", FIG_DIR)
