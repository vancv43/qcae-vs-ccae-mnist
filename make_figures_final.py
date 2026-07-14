"""Generate all figures for the final (early-stopped) 4-model comparison
from results/results_final.json (real numbers only)."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import ClassicalCAE, QCAE, HybridQCAE, HybridQCAEConcat
from data_utils import load_binary_mnist, add_gaussian_noise

with open("results/results_final.json") as f:
    R = json.load(f)

FIG_DIR = "figures"
tags = ["CCAE", "QCAE", "Hybrid-QCAE-sum", "Hybrid-QCAE-concat"]
style = {
    "CCAE": ("tab:gray", "-"),
    "QCAE": ("tab:blue", "-"),
    "Hybrid-QCAE-sum": ("tab:green", "-"),
    "Hybrid-QCAE-concat": ("tab:purple", "--"),
}

# Figure: validation SSIM vs epoch, with each model's chosen early-stop point marked
plt.figure(figsize=(6, 4.2))
for tag in tags:
    c, ls = style[tag]
    curve = R["val_curves"][tag]
    epochs = [e for e, _ in curve]
    vals = [v for _, v in curve]
    plt.plot(epochs, vals, label=tag, color=c, linestyle=ls, linewidth=1.6)
    best_epoch = R["results"][tag]["best_epoch"]
    best_val = R["results"][tag]["best_val_ssim"]
    plt.scatter([best_epoch], [best_val], color=c, marker="o", s=45, zorder=5, edgecolor="black", linewidth=0.6)
plt.xlabel("Epoch")
plt.ylabel("Validation SSIM (sigma=0.5)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/val_ssim_curves.png", dpi=300)
plt.close()

# Figure: SSIM and PSNR by sigma, side by side, 4 models
sigmas = R["config"]["eval_sigmas"]
x = np.arange(len(sigmas))
width = 0.2
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for i, tag in enumerate(tags):
    c, _ = style[tag]
    ssim_vals = [R["results"][tag]["ssim_by_sigma"][str(s)] for s in sigmas]
    psnr_vals = [R["results"][tag]["psnr_by_sigma"][str(s)] for s in sigmas]
    axes[0].bar(x + i * width, ssim_vals, width=width, label=tag, color=c)
    axes[1].bar(x + i * width, psnr_vals, width=width, label=tag, color=c)
axes[0].set_xticks(x + 1.5 * width); axes[0].set_xticklabels([str(s) for s in sigmas])
axes[0].set_xlabel("Gaussian noise sigma"); axes[0].set_ylabel("Test-set SSIM")
axes[0].legend(fontsize=7)
axes[1].set_xticks(x + 1.5 * width); axes[1].set_xticklabels([str(s) for s in sigmas])
axes[1].set_xlabel("Gaussian noise sigma"); axes[1].set_ylabel("Test-set PSNR (dB)")
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/metrics_by_sigma_final.png", dpi=300)
plt.close()

# Figure: qualitative denoising examples at sigma=0.5, using each model's
# early-stopped checkpoint
xtr_all, ytr_all, xte, yte = load_binary_mnist(
    n_train_per_class=R["config"]["n_train_per_class"] + R["config"]["n_val_per_class"],
    n_test_per_class=R["config"]["n_test_per_class"], seed=0,
)
sigma_show = 0.5
noisy_test = add_gaussian_noise(xte, sigma_show, seed=3000 + int(sigma_show * 100))
idx = [0, 1, 2, 3]

models = {}
for tag in tags:
    hp = R["results"][tag]
    if tag == "CCAE":
        m = ClassicalCAE(hidden_channels=R["config"]["hidden_channels"])
    elif tag == "QCAE":
        m = QCAE(p_layers=R["config"]["qcae_depth"], hidden_channels=R["config"]["hidden_channels"])
    elif tag == "Hybrid-QCAE-sum":
        m = HybridQCAE(p_layers=R["config"]["qcae_depth"], hidden_channels=R["config"]["hidden_channels"], alpha=R["config"]["best_alpha"])
    else:
        m = HybridQCAEConcat(p_layers=R["config"]["qcae_depth"], hidden_channels=R["config"]["hidden_channels"])
    m.load_state_dict(torch.load(f"results/model_{tag}_earlystop.pt"))
    m.eval()
    models[tag] = m

nte = torch.tensor(noisy_test[idx]).unsqueeze(1)
xte_show = xte[idx]

short_names = {"CCAE": "CCAE", "QCAE": "QCAE", "Hybrid-QCAE-sum": "Hybrid-sum", "Hybrid-QCAE-concat": "Hybrid-concat"}
rows = ["Original", "Noisy"] + [short_names[t] for t in tags]
fig, axes = plt.subplots(len(rows), len(idx), figsize=(1.15 * len(idx), 0.95 * len(rows)))
plt.subplots_adjust(hspace=0.08, wspace=0.08)
for j in range(len(idx)):
    axes[0, j].imshow(xte_show[j], cmap="gray", vmin=0, vmax=1)
    axes[1, j].imshow(noisy_test[idx][j], cmap="gray", vmin=0, vmax=1)
    for r_i, tag in enumerate(tags):
        with torch.no_grad():
            out = models[tag](nte)
        axes[2 + r_i, j].imshow(out[j, 0].numpy(), cmap="gray", vmin=0, vmax=1)
for r_i, name in enumerate(rows):
    axes[r_i, 0].set_ylabel(name, fontsize=8)
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/denoising_examples_final.png", dpi=300, bbox_inches="tight")
plt.close()

print("Figures written to", FIG_DIR)
