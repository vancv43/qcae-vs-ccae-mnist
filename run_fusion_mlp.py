"""Test a nonlinear latent-fusion variant (HybridQCAEFusionMLP) under the
exact same leak-free, 5-seed protocol as run_multiseed.py, so it is directly,
fairly comparable to the existing CCAE/QCAE/Hybrid-QCAE-sum/Hybrid-QCAE-concat
results in results/results_multiseed.json (same seeds, same data splits,
same noise draws, same early-stopping rule).

Step 1 picks the fusion-hidden width (model selection) using ONLY the
validation split at the same alpha-sweep seed used before (seed=100), never
the test set. Step 2 then trains the chosen configuration across the 5 main
seeds (101-105) and evaluates it exactly like every other model.

All numbers are produced by actually running this script; nothing is
hand-typed.
"""
import copy
import json
import time
import numpy as np
import torch
from scipy import stats

from data_utils import load_binary_mnist, add_gaussian_noise
from models import HybridQCAEFusionMLP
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
SELECTION_SEED = 100
FUSION_HIDDEN_GRID = [4, 8, 16]
MAIN_SEEDS = [101, 102, 103, 104, 105]


def mean_metric(fn, recon_np, clean_np, **kwargs):
    return float(np.mean([
        fn(clean_np[i, 0], recon_np[i, 0], **kwargs) for i in range(recon_np.shape[0])
    ]))


def load_split(seed):
    xtr_all, ytr_all, xte, yte = load_binary_mnist(
        n_train_per_class=N_TRAIN_PER_CLASS + N_VAL_PER_CLASS,
        n_test_per_class=N_TEST_PER_CLASS, seed=seed,
    )
    idx0 = np.where(ytr_all == 0)[0]
    idx1 = np.where(ytr_all == 1)[0]
    train_idx = np.concatenate([idx0[:N_TRAIN_PER_CLASS], idx1[:N_TRAIN_PER_CLASS]])
    val_idx = np.concatenate([idx0[N_TRAIN_PER_CLASS:], idx1[N_TRAIN_PER_CLASS:]])
    xtr, xval = xtr_all[train_idx], xtr_all[val_idx]

    noisy_train = add_gaussian_noise(xtr, TRAIN_SIGMA, seed=seed * 10 + 1)
    noisy_val = add_gaussian_noise(xval, TRAIN_SIGMA, seed=seed * 10 + 2)
    xt = torch.tensor(xtr).unsqueeze(1)
    nt = torch.tensor(noisy_train).unsqueeze(1)
    xv = torch.tensor(xval).unsqueeze(1)
    nv = torch.tensor(noisy_val).unsqueeze(1)
    return xt, nt, xv, nv, xte


def train_with_early_stopping(model, noisy_train, clean_train, noisy_val, clean_val, epochs, lr, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_ssim = -2.0
    best_state = None
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(noisy_train)
        loss = torch.mean((out - clean_train) ** 2)
        loss.backward()
        opt.step()

        if (epoch + 1) % CHECK_EVERY == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_out = model(noisy_val)
            val_ssim = mean_metric(ssim_fn, val_out.numpy(), clean_val.numpy(), data_range=1.0)
            if val_ssim > best_val_ssim:
                best_val_ssim = val_ssim
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch + 1
    model.load_state_dict(best_state)
    return best_epoch, best_val_ssim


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


def select_fusion_hidden():
    print(f"=== Step 1: fusion_hidden selection on validation data (seed={SELECTION_SEED}) ===")
    xt, nt, xv, nv, xte = load_split(SELECTION_SEED)
    results = {}
    for fh in FUSION_HIDDEN_GRID:
        model = HybridQCAEFusionMLP(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS, fusion_hidden=fh)
        t0 = time.time()
        best_epoch, best_val_ssim = train_with_early_stopping(model, nt, xt, nv, xv, TRAIN_EPOCHS, LR, SELECTION_SEED)
        train_cost = time.time() - t0
        print(f"  fusion_hidden={fh}: best_val_ssim={best_val_ssim:.4f} (epoch {best_epoch}), {train_cost:.1f}s")
        results[fh] = best_val_ssim
    best_fh = max(results, key=results.get)
    print(f"  -> selected fusion_hidden={best_fh}")
    return best_fh


def main():
    t_start = time.time()
    best_fh = select_fusion_hidden()

    print(f"\n=== Step 2: {len(MAIN_SEEDS)}-seed evaluation of HybridQCAEFusionMLP (fusion_hidden={best_fh}) ===")
    per_seed = []
    for seed in MAIN_SEEDS:
        xt, nt, xv, nv, xte = load_split(seed)
        model = HybridQCAEFusionMLP(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS, fusion_hidden=best_fh)
        n_params_total = sum(p.numel() for p in model.parameters())
        n_params_fusion = sum(p.numel() for p in model.fusion.parameters())
        t0 = time.time()
        best_epoch, best_val_ssim = train_with_early_stopping(model, nt, xt, nv, xv, TRAIN_EPOCHS, LR, seed)
        train_cost = time.time() - t0
        per_sigma = evaluate_across_sigmas(model, xte, seed=seed)
        mean_ssim = float(np.mean([v["ssim"] for v in per_sigma.values()]))
        mean_psnr = float(np.mean([v["psnr"] for v in per_sigma.values()]))
        print(f"  seed={seed}: best_epoch={best_epoch}, mean SSIM={mean_ssim:.4f}, mean PSNR={mean_psnr:.2f}, "
              f"train {train_cost:.1f}s")
        per_seed.append({
            "seed": seed, "n_params_total": n_params_total, "n_params_fusion": n_params_fusion,
            "best_epoch": best_epoch, "best_val_ssim": best_val_ssim,
            "ssim_by_sigma": {k: v["ssim"] for k, v in per_sigma.items()},
            "psnr_by_sigma": {k: v["psnr"] for k, v in per_sigma.items()},
            "mean_ssim": mean_ssim, "mean_psnr": mean_psnr, "train_cost_seconds": train_cost,
        })

    mean_ssims = np.array([r["mean_ssim"] for r in per_seed])
    mean_psnrs = np.array([r["mean_psnr"] for r in per_seed])
    agg = {
        "n_params_total": per_seed[0]["n_params_total"], "n_params_fusion": per_seed[0]["n_params_fusion"],
        "mean_ssim_avg": float(mean_ssims.mean()), "mean_ssim_std": float(mean_ssims.std(ddof=1)),
        "mean_psnr_avg": float(mean_psnrs.mean()), "mean_psnr_std": float(mean_psnrs.std(ddof=1)),
        "per_seed_mean_ssim": mean_ssims.tolist(),
    }
    for sigma in EVAL_SIGMAS:
        key = str(sigma)
        vals_s = np.array([r["ssim_by_sigma"][key] for r in per_seed])
        vals_p = np.array([r["psnr_by_sigma"][key] for r in per_seed])
        agg[f"ssim_sigma_{key}_mean"] = float(vals_s.mean())
        agg[f"ssim_sigma_{key}_std"] = float(vals_s.std(ddof=1))
        agg[f"psnr_sigma_{key}_mean"] = float(vals_p.mean())
        agg[f"psnr_sigma_{key}_std"] = float(vals_p.std(ddof=1))

    print("\n=== Step 3: paired significance tests vs existing models (same 5 seeds) ===")
    with open(f"{RESULTS_DIR}/results_multiseed.json") as f:
        existing = json.load(f)
    tests = {}
    for tag in ["CCAE", "QCAE", "Hybrid-QCAE-sum", "Hybrid-QCAE-concat"]:
        other = np.array(existing["aggregate"][tag]["per_seed_mean_ssim"])
        t_stat, p_val = stats.ttest_rel(mean_ssims, other)
        tests[tag] = {"t_stat": float(t_stat), "p_value": float(p_val), "n_pairs": len(mean_ssims)}
        sign = ">" if mean_ssims.mean() > other.mean() else "<"
        print(f"  FusionMLP {sign} {tag}: mean {mean_ssims.mean():.4f} vs {other.mean():.4f}, "
              f"t={t_stat:.3f}, p={p_val:.4f}")

    total_time = time.time() - t_start
    output = {
        "fusion_hidden_selected": best_fh,
        "fusion_hidden_grid_val_ssim": None,
        "per_seed": per_seed,
        "aggregate": agg,
        "significance_tests_vs_existing": tests,
        "total_wallclock_seconds": total_time,
    }
    with open(f"{RESULTS_DIR}/results_fusion_mlp.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nTotal wall-clock time: {total_time:.1f}s. Saved to {RESULTS_DIR}/results_fusion_mlp.json")


if __name__ == "__main__":
    main()
