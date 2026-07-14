"""Multi-seed, statistically grounded comparison of CCAE, QCAE, Hybrid-QCAE-sum,
and Hybrid-QCAE-concat, addressing the manuscript review's request for
mean +/- standard deviation, a real (non-leaky) validation-based sweep of the
fusion weight alpha, and training/inference time reporting.

Two honesty fixes relative to the earlier single-seed pipeline
(sweep_alpha.py, run_final.py):

1. sweep_alpha.py picked alpha by looking at *test-set* SSIM/PSNR, which is
   data leakage (the test set is supposed to stay untouched until the very
   final evaluation). Step 1 below redoes the alpha sweep using only the
   held-out *validation* split, with the same early-stopping protocol as the
   main comparison, so alpha is chosen exactly as the paper describes it.

2. Every previous run used a single fixed seed (data split, noise draws, and
   model initialization all fixed), so there was no way to report a standard
   deviation or run a significance test. Step 2 below repeats the entire
   pipeline, data split included, for N_SEEDS independent replicates and
   aggregates mean +/- std, plus a paired t-test between the proposed model
   and each baseline.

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
ALPHA_SWEEP_SEED = 100
ALPHAS_TO_TRY = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
N_SEEDS = 5
MAIN_SEEDS = [101, 102, 103, 104, 105]
INFERENCE_REPEATS = 50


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
    return per_sigma, nte


def measure_inference_time(model, nte):
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(nte)
        t0 = time.time()
        for _ in range(INFERENCE_REPEATS):
            model(nte)
        elapsed = time.time() - t0
    per_batch_ms = 1000.0 * elapsed / INFERENCE_REPEATS
    per_image_us = 1e6 * elapsed / (INFERENCE_REPEATS * nte.shape[0])
    return per_batch_ms, per_image_us


def run_alpha_sweep():
    print("=== Step 1: validation-based alpha sweep (seed=%d) ===" % ALPHA_SWEEP_SEED)
    xt, nt, xv, nv, xte = load_split(ALPHA_SWEEP_SEED)
    sweep = {}
    for alpha in ALPHAS_TO_TRY:
        model = HybridQCAE(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS, alpha=alpha)
        t0 = time.time()
        losses, best_epoch, best_val_ssim, val_curve = train_with_early_stopping(
            model, nt, xt, nv, xv, TRAIN_EPOCHS, LR, ALPHA_SWEEP_SEED
        )
        train_cost = time.time() - t0
        per_sigma, _ = evaluate_across_sigmas(model, xte, seed=ALPHA_SWEEP_SEED)
        mean_ssim = float(np.mean([v["ssim"] for v in per_sigma.values()]))
        print(f"  alpha={alpha:.1f}: best_val_ssim={best_val_ssim:.4f} (epoch {best_epoch}), "
              f"test mean SSIM={mean_ssim:.4f}, {train_cost:.1f}s")
        sweep[str(alpha)] = {
            "alpha": alpha, "best_epoch": best_epoch, "best_val_ssim": best_val_ssim,
            "test_mean_ssim": mean_ssim, "train_cost_seconds": train_cost,
        }
    best_alpha = max(sweep.values(), key=lambda r: r["best_val_ssim"])["alpha"]
    print(f"  -> best alpha by validation SSIM: {best_alpha}")
    return sweep, best_alpha


def run_main_comparison(best_alpha):
    print(f"\n=== Step 2: {N_SEEDS}-seed comparison (fusion weight alpha={best_alpha}) ===")
    configs = {
        "CCAE": lambda: ClassicalCAE(hidden_channels=HIDDEN_CHANNELS),
        "QCAE": lambda: QCAE(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS),
        "Hybrid-QCAE-sum": lambda: HybridQCAE(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS, alpha=best_alpha),
        "Hybrid-QCAE-concat": lambda: HybridQCAEConcat(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS),
    }
    per_seed_runs = {tag: [] for tag in configs}

    for seed in MAIN_SEEDS:
        print(f"\n--- replicate seed={seed} ---")
        xt, nt, xv, nv, xte = load_split(seed)
        for tag, ctor in configs.items():
            model = ctor()
            n_params_total = sum(p.numel() for p in model.parameters())
            n_params_quantum = sum(p.numel() for p in model.quantum.parameters()) if hasattr(model, "quantum") else 0
            t0 = time.time()
            losses, best_epoch, best_val_ssim, val_curve = train_with_early_stopping(
                model, nt, xt, nv, xv, TRAIN_EPOCHS, LR, seed
            )
            train_cost = time.time() - t0
            per_sigma, nte_05 = evaluate_across_sigmas(model, xte, seed=seed)
            per_batch_ms, per_image_us = measure_inference_time(model, nte_05)
            mean_ssim = float(np.mean([v["ssim"] for v in per_sigma.values()]))
            mean_psnr = float(np.mean([v["psnr"] for v in per_sigma.values()]))
            print(f"  {tag}: best_epoch={best_epoch}, mean SSIM={mean_ssim:.4f}, mean PSNR={mean_psnr:.2f}, "
                  f"train {train_cost:.1f}s, infer {per_batch_ms:.2f} ms/200-img batch")
            per_seed_runs[tag].append({
                "seed": seed, "n_params_total": n_params_total, "n_params_quantum": n_params_quantum,
                "best_epoch": best_epoch, "best_val_ssim": best_val_ssim,
                "ssim_by_sigma": {k: v["ssim"] for k, v in per_sigma.items()},
                "psnr_by_sigma": {k: v["psnr"] for k, v in per_sigma.items()},
                "mean_ssim": mean_ssim, "mean_psnr": mean_psnr,
                "train_cost_seconds": train_cost,
                "inference_ms_per_batch": per_batch_ms, "inference_us_per_image": per_image_us,
            })
    return per_seed_runs


def aggregate(per_seed_runs):
    agg = {}
    for tag, runs in per_seed_runs.items():
        mean_ssims = np.array([r["mean_ssim"] for r in runs])
        mean_psnrs = np.array([r["mean_psnr"] for r in runs])
        train_costs = np.array([r["train_cost_seconds"] for r in runs])
        infer_ms = np.array([r["inference_ms_per_batch"] for r in runs])
        ssim_by_sigma_mean = {}
        ssim_by_sigma_std = {}
        psnr_by_sigma_mean = {}
        psnr_by_sigma_std = {}
        for sigma in EVAL_SIGMAS:
            key = str(sigma)
            vals_s = np.array([r["ssim_by_sigma"][key] for r in runs])
            vals_p = np.array([r["psnr_by_sigma"][key] for r in runs])
            ssim_by_sigma_mean[key] = float(vals_s.mean())
            ssim_by_sigma_std[key] = float(vals_s.std(ddof=1))
            psnr_by_sigma_mean[key] = float(vals_p.mean())
            psnr_by_sigma_std[key] = float(vals_p.std(ddof=1))
        agg[tag] = {
            "n_params_total": runs[0]["n_params_total"],
            "n_params_quantum": runs[0]["n_params_quantum"],
            "mean_ssim_avg": float(mean_ssims.mean()), "mean_ssim_std": float(mean_ssims.std(ddof=1)),
            "mean_psnr_avg": float(mean_psnrs.mean()), "mean_psnr_std": float(mean_psnrs.std(ddof=1)),
            "ssim_by_sigma_mean": ssim_by_sigma_mean, "ssim_by_sigma_std": ssim_by_sigma_std,
            "psnr_by_sigma_mean": psnr_by_sigma_mean, "psnr_by_sigma_std": psnr_by_sigma_std,
            "train_cost_seconds_mean": float(train_costs.mean()), "train_cost_seconds_std": float(train_costs.std(ddof=1)),
            "inference_ms_mean": float(infer_ms.mean()), "inference_ms_std": float(infer_ms.std(ddof=1)),
            "per_seed_mean_ssim": mean_ssims.tolist(),
        }
    return agg


def significance_tests(agg):
    hybrid = np.array(agg["Hybrid-QCAE-sum"]["per_seed_mean_ssim"])
    tests = {}
    for tag in ["CCAE", "QCAE", "Hybrid-QCAE-concat"]:
        other = np.array(agg[tag]["per_seed_mean_ssim"])
        t_stat, p_val = stats.ttest_rel(hybrid, other)
        tests[tag] = {"t_stat": float(t_stat), "p_value": float(p_val), "n_pairs": len(hybrid)}
        print(f"  paired t-test Hybrid-QCAE-sum vs {tag}: t={t_stat:.3f}, p={p_val:.4f} (n={len(hybrid)} seeds)")
    return tests


def main():
    t_start = time.time()
    sweep, best_alpha = run_alpha_sweep()
    per_seed_runs = run_main_comparison(best_alpha)
    agg = aggregate(per_seed_runs)
    print("\n=== Step 3: paired significance tests (mean SSIM across seeds) ===")
    tests = significance_tests(agg)
    total_time = time.time() - t_start

    output = {
        "alpha_sweep": sweep,
        "best_alpha": best_alpha,
        "per_seed_runs": per_seed_runs,
        "aggregate": agg,
        "significance_tests": tests,
        "config": {
            "n_train_per_class": N_TRAIN_PER_CLASS, "n_val_per_class": N_VAL_PER_CLASS,
            "n_test_per_class": N_TEST_PER_CLASS, "train_epochs": TRAIN_EPOCHS,
            "check_every": CHECK_EVERY, "train_sigma": TRAIN_SIGMA, "eval_sigmas": EVAL_SIGMAS,
            "lr": LR, "hidden_channels": HIDDEN_CHANNELS, "qcae_depth": QCAE_DEPTH,
            "n_seeds": N_SEEDS, "main_seeds": MAIN_SEEDS, "alpha_sweep_seed": ALPHA_SWEEP_SEED,
        },
        "total_wallclock_seconds": total_time,
    }
    with open(f"{RESULTS_DIR}/results_multiseed.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nTotal wall-clock time: {total_time:.1f}s. Results saved to {RESULTS_DIR}/results_multiseed.json")


if __name__ == "__main__":
    main()
