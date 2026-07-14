"""Regenerate ONE representative run (a single seed, matching one of the
main multi-seed replicates) using the fusion weight alpha actually selected
by the leak-free validation sweep in results/results_multiseed.json.

This exists purely to produce illustrative, single-run artifacts (per-epoch
validation curves, qualitative reconstructed images) that are consistent
with the headline alpha used everywhere else in the paper. The quantitative
claims in the paper come from the 5-seed aggregate in results_multiseed.json,
not from this single run; this script only supplies Figures 4 and 6.
"""
import copy
import json
import numpy as np
import torch

from data_utils import load_binary_mnist, add_gaussian_noise
from models import ClassicalCAE, QCAE, HybridQCAE, HybridQCAEConcat
from skimage.metrics import structural_similarity as ssim_fn, peak_signal_noise_ratio as psnr_fn

RESULTS_DIR = "results"
N_TRAIN_PER_CLASS = 400
N_VAL_PER_CLASS = 80
N_TEST_PER_CLASS = 100
TRAIN_EPOCHS = 150
CHECK_EVERY = 5
TRAIN_SIGMA = 0.5
EVAL_SIGMAS = [0.25, 0.5, 0.75, 1.0]
LR = 0.01
HIDDEN_CHANNELS = 16
QCAE_DEPTH = 2
REP_SEED = 101  # first of the main multiseed seeds, for full consistency


def mean_metric(fn, recon_np, clean_np, **kwargs):
    return float(np.mean([
        fn(clean_np[i, 0], recon_np[i, 0], **kwargs) for i in range(recon_np.shape[0])
    ]))


def train_with_early_stopping(model, noisy_train, clean_train, noisy_val, clean_val, epochs, lr, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    best_val_ssim = -2.0
    best_state = None
    best_epoch = 0
    val_curve = []
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(noisy_train)
        loss = torch.mean((out - clean_train) ** 2)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if (epoch + 1) % CHECK_EVERY == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_out = model(noisy_val)
            val_ssim = mean_metric(ssim_fn, val_out.numpy(), clean_val.numpy(), data_range=1.0)
            val_curve.append((epoch + 1, val_ssim))
            if val_ssim > best_val_ssim:
                best_val_ssim = val_ssim
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
    model.load_state_dict(best_state)
    return losses, best_epoch, best_val_ssim, val_curve


def evaluate_across_sigmas(model, x_test, seed):
    model.eval()
    per_sigma = {}
    for sigma in EVAL_SIGMAS:
        noisy_test = add_gaussian_noise(x_test, sigma, seed=seed * 10000 + int(sigma * 100))
        nte = torch.tensor(noisy_test).unsqueeze(1)
        xte = torch.tensor(x_test).unsqueeze(1)
        with torch.no_grad():
            out = model(nte)
        s = mean_metric(ssim_fn, out.numpy(), xte.numpy(), data_range=1.0)
        p = mean_metric(psnr_fn, out.numpy(), xte.numpy(), data_range=1.0)
        per_sigma[str(sigma)] = {"ssim": s, "psnr": p}
    return per_sigma


def main():
    with open(f"{RESULTS_DIR}/results_multiseed.json") as f:
        R = json.load(f)
    best_alpha = R["best_alpha"]
    print("Using best_alpha =", best_alpha, "seed =", REP_SEED)

    xtr_all, ytr_all, xte, yte = load_binary_mnist(
        n_train_per_class=N_TRAIN_PER_CLASS + N_VAL_PER_CLASS,
        n_test_per_class=N_TEST_PER_CLASS, seed=REP_SEED,
    )
    idx0 = np.where(ytr_all == 0)[0]
    idx1 = np.where(ytr_all == 1)[0]
    train_idx = np.concatenate([idx0[:N_TRAIN_PER_CLASS], idx1[:N_TRAIN_PER_CLASS]])
    val_idx = np.concatenate([idx0[N_TRAIN_PER_CLASS:], idx1[N_TRAIN_PER_CLASS:]])
    xtr, xval = xtr_all[train_idx], xtr_all[val_idx]

    noisy_train = add_gaussian_noise(xtr, TRAIN_SIGMA, seed=REP_SEED * 10 + 1)
    noisy_val = add_gaussian_noise(xval, TRAIN_SIGMA, seed=REP_SEED * 10 + 2)
    xt = torch.tensor(xtr).unsqueeze(1)
    nt = torch.tensor(noisy_train).unsqueeze(1)
    xv = torch.tensor(xval).unsqueeze(1)
    nv = torch.tensor(noisy_val).unsqueeze(1)

    configs = {
        "CCAE": lambda: ClassicalCAE(hidden_channels=HIDDEN_CHANNELS),
        "QCAE": lambda: QCAE(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS),
        "Hybrid-QCAE-sum": lambda: HybridQCAE(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS, alpha=best_alpha),
        "Hybrid-QCAE-concat": lambda: HybridQCAEConcat(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS),
    }

    results = {}
    val_curves = {}
    for tag, ctor in configs.items():
        print(f"=== {tag} ===")
        model = ctor()
        losses, best_epoch, best_val_ssim, val_curve = train_with_early_stopping(
            model, nt, xt, nv, xv, TRAIN_EPOCHS, LR, REP_SEED
        )
        per_sigma = evaluate_across_sigmas(model, xte, seed=REP_SEED)
        print(f"  best_epoch={best_epoch}, best_val_ssim={best_val_ssim:.4f}")
        results[tag] = {
            "best_epoch": best_epoch, "best_val_ssim": best_val_ssim,
            "ssim_by_sigma": {k: v["ssim"] for k, v in per_sigma.items()},
            "psnr_by_sigma": {k: v["psnr"] for k, v in per_sigma.items()},
        }
        val_curves[tag] = val_curve
        torch.save(model.state_dict(), f"{RESULTS_DIR}/model_{tag}_representative.pt")

    output = {
        "results": results, "val_curves": val_curves, "best_alpha": best_alpha, "rep_seed": REP_SEED,
        "config": {
            "n_train_per_class": N_TRAIN_PER_CLASS, "n_val_per_class": N_VAL_PER_CLASS,
            "n_test_per_class": N_TEST_PER_CLASS, "hidden_channels": HIDDEN_CHANNELS,
            "qcae_depth": QCAE_DEPTH, "best_alpha": best_alpha, "eval_sigmas": EVAL_SIGMAS,
        },
    }
    with open(f"{RESULTS_DIR}/results_representative.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Saved results/results_representative.json")


if __name__ == "__main__":
    main()
