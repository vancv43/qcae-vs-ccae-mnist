"""GAP-closing attempt: does giving the quantum branch more qubits (8
instead of 4) let Hybrid-QCAE-sum genuinely beat CCAE? Motivated by the
alpha-sensitivity finding (validation SSIM peaks near alpha=0.1, barely
above alpha=0 i.e. classical-only), which suggested the 4-qubit quantum
branch has too little useful information to contribute. This uses the new
QAOAInspiredLayerFast (verified numerically identical to the original
dense-matrix implementation, ~128x faster at n=8) to make an 8-qubit run
actually tractable.

For a fair comparison, CCAE's own classical latent width is ALSO increased
to n=8 (otherwise a win could just mean "more classical latent room helps",
not "the quantum branch itself helps"), and every other setting (encoder
depth, hidden width, training protocol, seeds) is identical to the
established 4-qubit results in results_multiseed.json.

Step 1 (leak-free): sweep alpha on validation data only (seed=100).
Step 2: confirm CCAE-8, QCAE-8, and Hybrid-QCAE-sum-8 across the same 5
main seeds (101-105) used throughout this project.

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
from models import ClassicalCAE, QCAE, HybridQCAE
from skimage.metrics import structural_similarity as ssim_fn, peak_signal_noise_ratio as psnr_fn

RESULTS_DIR = "results"
N_QUBITS = 8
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
ALPHAS_TO_TRY = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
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


def main():
    t_start = time.time()
    print(f"=== Step 1: alpha sweep at n_qubits={N_QUBITS} (seed={SELECTION_SEED} validation only) ===")
    xt, nt, xv, nv, xte = load_split(SELECTION_SEED)
    sweep = {}
    for alpha in ALPHAS_TO_TRY:
        model = HybridQCAE(n_qubits=N_QUBITS, p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS,
                            alpha=alpha, fast=True)
        t0 = time.time()
        best_epoch, best_val_ssim = train_with_early_stopping(model, nt, xt, nv, xv, TRAIN_EPOCHS, LR, SELECTION_SEED)
        cost = time.time() - t0
        sweep[str(alpha)] = best_val_ssim
        print(f"  alpha={alpha}: val_ssim={best_val_ssim:.4f} (epoch {best_epoch}), {cost:.1f}s")
    best_alpha = max(sweep, key=sweep.get)
    best_alpha = float(best_alpha)
    print(f"  -> best alpha: {best_alpha}")

    print(f"\n=== Step 2: {len(MAIN_SEEDS)}-seed confirmation at n_qubits={N_QUBITS} ===")
    configs = {
        "CCAE-8q": lambda: ClassicalCAE(latent_dim=N_QUBITS, hidden_channels=HIDDEN_CHANNELS),
        "QCAE-8q": lambda: QCAE(n_qubits=N_QUBITS, p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS, fast=True),
        "Hybrid-QCAE-sum-8q": lambda: HybridQCAE(n_qubits=N_QUBITS, p_layers=QCAE_DEPTH,
                                                  hidden_channels=HIDDEN_CHANNELS, alpha=best_alpha, fast=True),
    }
    per_seed_runs = {tag: [] for tag in configs}
    for seed in MAIN_SEEDS:
        print(f"\n--- seed={seed} ---")
        xt_s, nt_s, xv_s, nv_s, xte_s = load_split(seed)
        for tag, ctor in configs.items():
            model = ctor()
            n_params_total = sum(p.numel() for p in model.parameters())
            t0 = time.time()
            best_epoch, best_val_ssim = train_with_early_stopping(model, nt_s, xt_s, nv_s, xv_s, TRAIN_EPOCHS, LR, seed)
            train_cost = time.time() - t0
            per_sigma = evaluate_across_sigmas(model, xte_s, seed=seed)
            mean_ssim = float(np.mean([v["ssim"] for v in per_sigma.values()]))
            mean_psnr = float(np.mean([v["psnr"] for v in per_sigma.values()]))
            print(f"  {tag}: best_epoch={best_epoch}, mean SSIM={mean_ssim:.4f}, mean PSNR={mean_psnr:.2f}, "
                  f"train {train_cost:.1f}s, params={n_params_total}")
            per_seed_runs[tag].append({
                "seed": seed, "n_params_total": n_params_total, "best_epoch": best_epoch,
                "best_val_ssim": best_val_ssim,
                "ssim_by_sigma": {k: v["ssim"] for k, v in per_sigma.items()},
                "psnr_by_sigma": {k: v["psnr"] for k, v in per_sigma.items()},
                "mean_ssim": mean_ssim, "mean_psnr": mean_psnr, "train_cost_seconds": train_cost,
            })

    agg = {}
    for tag, runs in per_seed_runs.items():
        mean_ssims = np.array([r["mean_ssim"] for r in runs])
        mean_psnrs = np.array([r["mean_psnr"] for r in runs])
        agg[tag] = {
            "mean_ssim_avg": float(mean_ssims.mean()), "mean_ssim_std": float(mean_ssims.std(ddof=1)),
            "mean_psnr_avg": float(mean_psnrs.mean()), "mean_psnr_std": float(mean_psnrs.std(ddof=1)),
            "per_seed_mean_ssim": mean_ssims.tolist(),
            "n_params_total": runs[0]["n_params_total"],
        }

    print(f"\n=== Step 3: paired significance tests (8-qubit models) ===")
    tests = {}
    hybrid_seeds = np.array(agg["Hybrid-QCAE-sum-8q"]["per_seed_mean_ssim"])
    for tag in ["CCAE-8q", "QCAE-8q"]:
        other = np.array(agg[tag]["per_seed_mean_ssim"])
        t_stat, p_val = stats.ttest_rel(hybrid_seeds, other)
        tests[tag] = {"t_stat": float(t_stat), "p_value": float(p_val), "n_pairs": len(hybrid_seeds)}
        sign = ">" if hybrid_seeds.mean() > other.mean() else "<"
        print(f"  Hybrid-QCAE-sum-8q {sign} {tag}: mean {hybrid_seeds.mean():.4f} vs {other.mean():.4f}, "
              f"t={t_stat:.3f}, p={p_val:.4f}")

    print("\n=== Also comparing 8-qubit Hybrid-sum against the ORIGINAL 4-qubit results ===")
    with open(f"{RESULTS_DIR}/results_multiseed.json") as f:
        existing = json.load(f)
    for tag in ["CCAE", "Hybrid-QCAE-sum"]:
        other = np.array(existing["aggregate"][tag]["per_seed_mean_ssim"])
        t_stat, p_val = stats.ttest_rel(hybrid_seeds, other)
        sign = ">" if hybrid_seeds.mean() > other.mean() else "<"
        print(f"  Hybrid-QCAE-sum-8q {sign} {tag} (4-qubit run): mean {hybrid_seeds.mean():.4f} vs {other.mean():.4f}, "
              f"t={t_stat:.3f}, p={p_val:.4f}")

    total_time = time.time() - t_start
    output = {
        "n_qubits": N_QUBITS, "alpha_sweep": sweep, "best_alpha": best_alpha,
        "per_seed_runs": per_seed_runs, "aggregate": agg,
        "significance_tests": tests, "total_wallclock_seconds": total_time,
    }
    with open(f"{RESULTS_DIR}/results_8qubit.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nTotal wall-clock time: {total_time:.1f}s. Saved to {RESULTS_DIR}/results_8qubit.json")


if __name__ == "__main__":
    main()
