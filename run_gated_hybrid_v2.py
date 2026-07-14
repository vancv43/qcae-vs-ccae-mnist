"""HybridQCAEGated (gated residual fusion + BatchNorm branch normalization,
see models.py for the bug-fix history), tested under the EXACT SAME
training protocol as every other model in this project (run_multiseed.py):
plain Adam, single lr=0.01, pure MSE loss, checkpoint every 5 epochs up to
150, best-validation-SSIM checkpoint kept. This is a deliberate reversion
from the compound-loss / param-group-LR recipe in run_gated_hybrid.py,
which was diagnosed (via a direct side-by-side smoke test) to underperform
this simple, already-proven recipe for this architecture.

Step 1 (leak-free): search p in {1,2}, gate_dim in {scalar,vector}, gate_init
in {0.05,0.1} on validation data only, seed=100 (same selection seed as the
original alpha sweep). Step 2: confirm the best config across the same 5
main seeds (101-105) used for every other model's results_multiseed.json
entry, for a directly paired comparison.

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
from models import HybridQCAEGated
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
SELECTION_SEED = 100
MAIN_SEEDS = [101, 102, 103, 104, 105]
SEARCH_GRID = [
    {"p_layers": p, "gate_dim": gd, "gate_init": gi}
    for p in [1, 2] for gd in ["scalar", "vector"] for gi in [0.05, 0.10]
]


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
    print("=== Step 1: search p x gate_dim x gate_init (seed=100 validation only) ===")
    xt, nt, xv, nv, xte = load_split(SELECTION_SEED)
    search_results = {}
    for cfg in SEARCH_GRID:
        model = HybridQCAEGated(p_layers=cfg["p_layers"], hidden_channels=HIDDEN_CHANNELS,
                                 gate_dim=cfg["gate_dim"], gate_init=cfg["gate_init"])
        t0 = time.time()
        best_epoch, best_val_ssim = train_with_early_stopping(model, nt, xt, nv, xv, TRAIN_EPOCHS, LR, SELECTION_SEED)
        cost = time.time() - t0
        key = (cfg["p_layers"], cfg["gate_dim"], cfg["gate_init"])
        search_results[key] = best_val_ssim
        print(f"  p={cfg['p_layers']} gate_dim={cfg['gate_dim']} gate_init={cfg['gate_init']}: "
              f"val_ssim={best_val_ssim:.4f} (epoch {best_epoch}), {cost:.1f}s")
    best_key = max(search_results, key=search_results.get)
    best_cfg = {"p_layers": best_key[0], "gate_dim": best_key[1], "gate_init": best_key[2]}
    print(f"  -> best config: {best_cfg} (val_ssim={search_results[best_key]:.4f})")

    print(f"\n=== Step 2: {len(MAIN_SEEDS)}-seed confirmation of best config ===")
    per_seed = []
    for seed in MAIN_SEEDS:
        xt_s, nt_s, xv_s, nv_s, xte_s = load_split(seed)
        model = HybridQCAEGated(p_layers=best_cfg["p_layers"], hidden_channels=HIDDEN_CHANNELS,
                                 gate_dim=best_cfg["gate_dim"], gate_init=best_cfg["gate_init"])
        n_params_total = sum(p.numel() for p in model.parameters())
        t0 = time.time()
        best_epoch, best_val_ssim = train_with_early_stopping(model, nt_s, xt_s, nv_s, xv_s, TRAIN_EPOCHS, LR, seed)
        train_cost = time.time() - t0
        gate_final = float(model.gate_value().mean().item())
        t0i = time.time()
        for _ in range(50):
            with torch.no_grad():
                model(nt_s[:200] if nt_s.shape[0] >= 200 else nt_s)
        infer_ms = 1000.0 * (time.time() - t0i) / 50
        per_sigma = evaluate_across_sigmas(model, xte_s, seed=seed)
        mean_ssim = float(np.mean([v["ssim"] for v in per_sigma.values()]))
        mean_psnr = float(np.mean([v["psnr"] for v in per_sigma.values()]))
        print(f"  seed={seed}: best_epoch={best_epoch}, gate={gate_final:.4f}, "
              f"mean SSIM={mean_ssim:.4f}, mean PSNR={mean_psnr:.2f}, train {train_cost:.1f}s")
        per_seed.append({
            "seed": seed, "best_epoch": best_epoch, "best_val_ssim": best_val_ssim,
            "gate_final": gate_final, "n_params_total": n_params_total,
            "ssim_by_sigma": {k: v["ssim"] for k, v in per_sigma.items()},
            "psnr_by_sigma": {k: v["psnr"] for k, v in per_sigma.items()},
            "mean_ssim": mean_ssim, "mean_psnr": mean_psnr,
            "train_cost_seconds": train_cost, "inference_ms_per_batch": infer_ms,
        })

    mean_ssims = np.array([r["mean_ssim"] for r in per_seed])
    mean_psnrs = np.array([r["mean_psnr"] for r in per_seed])
    train_costs = np.array([r["train_cost_seconds"] for r in per_seed])
    infer_mss = np.array([r["inference_ms_per_batch"] for r in per_seed])
    agg = {
        "mean_ssim_avg": float(mean_ssims.mean()), "mean_ssim_std": float(mean_ssims.std(ddof=1)),
        "mean_psnr_avg": float(mean_psnrs.mean()), "mean_psnr_std": float(mean_psnrs.std(ddof=1)),
        "train_cost_seconds_mean": float(train_costs.mean()), "train_cost_seconds_std": float(train_costs.std(ddof=1)),
        "inference_ms_mean": float(infer_mss.mean()), "inference_ms_std": float(infer_mss.std(ddof=1)),
        "per_seed_mean_ssim": mean_ssims.tolist(),
        "n_params_total": per_seed[0]["n_params_total"],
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
        print(f"  GatedHybridV2 {sign} {tag}: mean {mean_ssims.mean():.4f} vs {other.mean():.4f}, "
              f"t={t_stat:.3f}, p={p_val:.4f}")

    total_time = time.time() - t_start
    output = {
        "best_cfg": best_cfg, "search_results": {str(k): v for k, v in search_results.items()},
        "per_seed": per_seed, "aggregate": agg,
        "significance_tests_vs_existing": tests,
        "total_wallclock_seconds": total_time,
    }
    with open(f"{RESULTS_DIR}/results_gated_hybrid_v2.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nTotal wall-clock time: {total_time:.1f}s. Saved to {RESULTS_DIR}/results_gated_hybrid_v2.json")


if __name__ == "__main__":
    main()
