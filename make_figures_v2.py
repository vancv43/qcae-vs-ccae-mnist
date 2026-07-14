"""Regenerate Figures 4, 5, and 6 so every figure in the manuscript is
consistent with (a) the leak-free, validation-selected fusion weight alpha
and (b) the 5-seed aggregate statistics, rather than the earlier single-run,
possibly-leaky alpha=0.2 pipeline.

Figure 4 (val_ssim_curves.png) and Figure 6 (denoising_examples_final.png)
come from results/results_representative.json, ONE representative run
(seed=101) used purely for illustration of training dynamics and visual
quality; they are explicitly captioned as such.

Figure 5 (metrics_by_sigma_final.png) comes directly from the 5-seed
aggregate in results/results_multiseed.json and is plotted with error bars
(mean +/- std), which is the statistically honest version of this figure.
"""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import ClassicalCAE, QCAE, HybridQCAE, HybridQCAEConcat
from data_utils import load_binary_mnist, add_gaussian_noise

FIG_DIR = "figures"
tags = ["CCAE", "QCAE", "Hybrid-QCAE-sum", "Hybrid-QCAE-concat"]
style = {
    "CCAE": ("tab:gray", "-"),
    "QCAE": ("tab:blue", "-"),
    "Hybrid-QCAE-sum": ("tab:green", "-"),
    "Hybrid-QCAE-concat": ("tab:purple", "--"),
}

with open("results/results_representative.json") as f:
    REP = json.load(f)
with open("results/results_multiseed.json") as f:
    MS = json.load(f)

# ---- Figure 4: validation SSIM curves (representative single run) ----
plt.figure(figsize=(6, 4.2))
for tag in tags:
    c, ls = style[tag]
    curve = REP["val_curves"][tag]
    epochs = [e for e, _ in curve]
    vals = [v for _, v in curve]
    plt.plot(epochs, vals, label=tag, color=c, linestyle=ls, linewidth=1.6)
    best_epoch = REP["results"][tag]["best_epoch"]
    best_val = REP["results"][tag]["best_val_ssim"]
    plt.scatter([best_epoch], [best_val], color=c, marker="o", s=45, zorder=5, edgecolor="black", linewidth=0.6)
plt.xlabel("Epoch")
plt.ylabel("Validation SSIM (sigma=0.5)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/val_ssim_curves.png", dpi=300)
plt.close()
print("Saved", f"{FIG_DIR}/val_ssim_curves.png")

# ---- Figure 5: SSIM/PSNR by sigma, mean +/- std across 5 seeds ----
agg = MS["aggregate"]
sigmas = MS["config"]["eval_sigmas"]
x = np.arange(len(sigmas))
width = 0.2
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for i, tag in enumerate(tags):
    c, _ = style[tag]
    ssim_means = [agg[tag]["ssim_by_sigma_mean"][str(s)] for s in sigmas]
    ssim_stds = [agg[tag]["ssim_by_sigma_std"][str(s)] for s in sigmas]
    psnr_means = [agg[tag]["psnr_by_sigma_mean"][str(s)] for s in sigmas]
    psnr_stds = [agg[tag]["psnr_by_sigma_std"][str(s)] for s in sigmas]
    axes[0].bar(x + i * width, ssim_means, width=width, yerr=ssim_stds, capsize=2, label=tag, color=c)
    axes[1].bar(x + i * width, psnr_means, width=width, yerr=psnr_stds, capsize=2, label=tag, color=c)
axes[0].set_xticks(x + 1.5 * width); axes[0].set_xticklabels([str(s) for s in sigmas])
axes[0].set_xlabel("Gaussian noise sigma"); axes[0].set_ylabel("Test-set SSIM (mean $\\pm$ std, 5 seeds)")
axes[0].legend(fontsize=7)
axes[1].set_xticks(x + 1.5 * width); axes[1].set_xticklabels([str(s) for s in sigmas])
axes[1].set_xlabel("Gaussian noise sigma"); axes[1].set_ylabel("Test-set PSNR, dB (mean $\\pm$ std, 5 seeds)")
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/metrics_by_sigma_final.png", dpi=300)
plt.close()
print("Saved", f"{FIG_DIR}/metrics_by_sigma_final.png")

# ---- Figure 6: qualitative reconstructions (representative single run) ----
best_alpha = REP["best_alpha"]
rep_seed = REP["rep_seed"]
cfg = REP["config"]
xtr_all, ytr_all, xte, yte = load_binary_mnist(
    n_train_per_class=cfg["n_train_per_class"] + cfg["n_val_per_class"],
    n_test_per_class=cfg["n_test_per_class"], seed=rep_seed,
)
sigma_show = 0.5
noisy_test = add_gaussian_noise(xte, sigma_show, seed=rep_seed * 10000 + int(sigma_show * 100))
idx = [0, 1, 2, 3]

models = {}
for tag in tags:
    if tag == "CCAE":
        m = ClassicalCAE(hidden_channels=cfg["hidden_channels"])
    elif tag == "QCAE":
        m = QCAE(p_layers=cfg["qcae_depth"], hidden_channels=cfg["hidden_channels"])
    elif tag == "Hybrid-QCAE-sum":
        m = HybridQCAE(p_layers=cfg["qcae_depth"], hidden_channels=cfg["hidden_channels"], alpha=best_alpha)
    else:
        m = HybridQCAEConcat(p_layers=cfg["qcae_depth"], hidden_channels=cfg["hidden_channels"])
    m.load_state_dict(torch.load(f"results/model_{tag}_representative.pt"))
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
print("Saved", f"{FIG_DIR}/denoising_examples_final.png")
