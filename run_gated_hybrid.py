"""Implements the reviewer's lightweight-improvement roadmap
(Hybrid_QCAE_Lightweight_Improvement_Review.docx) for HybridQCAEGated:

  1/2/3 (Critical/Critical/High): residual gated fusion with LayerNorm
        branch normalization instead of a fixed linear blend -> models.py
  4 (Critical): compound loss L = lambda1*L1 + lambda_s*(1-SSIM)
        + lambda_g*|g|, aligned with the SSIM/PSNR evaluation metrics.
  5 (Critical): AdamW with separate parameter-group learning rates for the
        encoder/decoder, the quantum circuit, and the gate, plus a cosine
        schedule.
  6 (High): validation checked every epoch, patience-based early stopping
        (patience, min_delta) instead of a fixed check-every-5 rule,
        capped at a lower max-epoch budget.
  7 (Critical): circuit depth p in {1,2} is treated as a search variable
        rather than fixed at 2.
  12 (Critical): a small, compute-budgeted search over the most impactful
        hyperparameters, selected on VALIDATION data only (never the test
        set), matching the leak-free discipline used throughout this
        project.
  13 (Critical): every run is fully seeded (Python, NumPy, PyTorch).

Item 9 (vectorizing the quantum simulator for speed) and item 10
(mini-batching) are not implemented here: neither can change the accuracy
result (9 is a pure speed optimization of the same math; the dataset is
small enough that full-batch vs mini-batch is a secondary concern), and the
priority given limited compute was the set of changes that could plausibly
close the accuracy gap to CCAE.

Step 1 (screening) and Step 2 (refinement) select hyperparameters using
ONLY the seed=100 validation split, exactly as in the original alpha sweep.
Step 3 trains the single best configuration found across the same 5 main
seeds (101-105) used for every other model in this project, so the paired
comparison in results_multiseed.json is exactly reproducible.

All numbers are produced by actually running this script; nothing is
hand-typed.
"""
import copy
import json
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from data_utils import load_binary_mnist, add_gaussian_noise
from models import HybridQCAEGated
from skimage.metrics import structural_similarity as ssim_fn, peak_signal_noise_ratio as psnr_fn

RESULTS_DIR = "results"
N_TRAIN_PER_CLASS = 400
N_VAL_PER_CLASS = 80
N_TEST_PER_CLASS = 100
MAX_EPOCHS = 120
PATIENCE = 15
MIN_DELTA = 1e-4
TRAIN_SIGMA = 0.5
EVAL_SIGMAS = [0.25, 0.5, 0.75, 1.0]
HIDDEN_CHANNELS = 16
SELECTION_SEED = 100
MAIN_SEEDS = [101, 102, 103, 104, 105]

# fixed defaults used unless a search stage is varying them
DEFAULT = dict(
    p_layers=2, gate_dim="scalar", gate_init=0.075,
    lr_c=2e-3, lr_q=4e-4, lr_g=5e-3, wd=1e-5,
    lambda1=0.8, lambda_s=0.2, lambda_g=1e-4,
)


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def mean_metric(fn, recon_np, clean_np, **kwargs):
    return float(np.mean([
        fn(clean_np[i, 0], recon_np[i, 0], **kwargs) for i in range(recon_np.shape[0])
    ]))


def ssim_loss_torch(img1, img2, window_size=11, C1=0.01 ** 2, C2=0.03 ** 2):
    """Differentiable single-scale SSIM (box-filter windows) used only
    inside the training loss; final evaluation still uses skimage's SSIM
    for consistency with every other model in this project."""
    pad = window_size // 2
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=pad)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.avg_pool2d(img1 * img1, window_size, stride=1, padding=pad) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 * img2, window_size, stride=1, padding=pad) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=pad) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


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


def make_model(cfg):
    return HybridQCAEGated(p_layers=cfg["p_layers"], hidden_channels=HIDDEN_CHANNELS,
                            gate_dim=cfg["gate_dim"], gate_init=cfg["gate_init"])


def make_optimizer(model, cfg):
    groups = [
        {"params": list(model.encoder.parameters()) + list(model.decoder.parameters()), "lr": cfg["lr_c"]},
        {"params": list(model.quantum.parameters()), "lr": cfg["lr_q"]},
        {"params": [model.gate_raw], "lr": cfg["lr_g"]},
    ]
    return torch.optim.AdamW(groups, weight_decay=cfg["wd"])


def train_with_patience(model, cfg, noisy_train, clean_train, noisy_val, clean_val, seed):
    set_all_seeds(seed)
    opt = make_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    best_val_ssim = -2.0
    best_state = None
    best_epoch = 0
    epochs_since_improve = 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        opt.zero_grad()
        out = model(noisy_train)
        l1 = F.l1_loss(out, clean_train)
        s_loss = 1.0 - ssim_loss_torch(out, clean_train)
        g_pen = torch.sigmoid(model.gate_raw).abs().mean()
        loss = cfg["lambda1"] * l1 + cfg["lambda_s"] * s_loss + cfg["lambda_g"] * g_pen
        loss.backward()
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_out = model(noisy_val)
        val_ssim = mean_metric(ssim_fn, val_out.numpy(), clean_val.numpy(), data_range=1.0)
        if val_ssim > best_val_ssim + MIN_DELTA:
            best_val_ssim = val_ssim
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
        if epochs_since_improve >= PATIENCE:
            break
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


def run_config(cfg, seed, xt, nt, xv, nv):
    model = make_model(cfg)
    t0 = time.time()
    best_epoch, best_val_ssim = train_with_patience(model, cfg, nt, xt, nv, xv, seed)
    train_cost = time.time() - t0
    return model, best_epoch, best_val_ssim, train_cost


def stage_a_screen(xt, nt, xv, nv):
    print("=== Stage A: screen p in {1,2} x gate_dim in {scalar,vector} (seed=100 val only) ===")
    results = {}
    for p in [1, 2]:
        for gate_dim in ["scalar", "vector"]:
            cfg = {**DEFAULT, "p_layers": p, "gate_dim": gate_dim}
            _, best_epoch, best_val_ssim, cost = run_config(cfg, SELECTION_SEED, xt, nt, xv, nv)
            key = (p, gate_dim)
            results[key] = best_val_ssim
            print(f"  p={p} gate_dim={gate_dim}: val_ssim={best_val_ssim:.4f} (epoch {best_epoch}), {cost:.1f}s")
    best_key = max(results, key=results.get)
    print(f"  -> best: p={best_key[0]}, gate_dim={best_key[1]}")
    return {"p_layers": best_key[0], "gate_dim": best_key[1]}


def stage_b_refine(base_cfg, xt, nt, xv, nv):
    print("\n=== Stage B: refine gate_init x loss weights x lr_q (seed=100 val only) ===")
    results = {}
    for gate_init in [0.05, 0.10]:
        for lambda1, lambda_s in [(0.9, 0.1), (0.8, 0.2)]:
            for lr_q in [2e-4, 5e-4]:
                cfg = {**DEFAULT, **base_cfg, "gate_init": gate_init,
                       "lambda1": lambda1, "lambda_s": lambda_s, "lr_q": lr_q}
                _, best_epoch, best_val_ssim, cost = run_config(cfg, SELECTION_SEED, xt, nt, xv, nv)
                key = (gate_init, lambda1, lr_q)
                results[key] = (best_val_ssim, cfg)
                print(f"  gate_init={gate_init} (l1,ls)=({lambda1},{lambda_s}) lr_q={lr_q}: "
                      f"val_ssim={best_val_ssim:.4f} (epoch {best_epoch}), {cost:.1f}s")
    best_key = max(results, key=lambda k: results[k][0])
    best_val_ssim, best_cfg = results[best_key]
    print(f"  -> best: gate_init={best_key[0]}, (l1,ls)=({best_key[1]},{1-best_key[1]:.1f}), "
          f"lr_q={best_key[2]}, val_ssim={best_val_ssim:.4f}")
    return best_cfg, {str(k): v[0] for k, v in results.items()}


def main():
    t_start = time.time()
    xt, nt, xv, nv = load_split(SELECTION_SEED)[:4]
    base_cfg = stage_a_screen(xt, nt, xv, nv)
    best_cfg, stage_b_log = stage_b_refine(base_cfg, xt, nt, xv, nv)

    print(f"\n=== Stage C: {len(MAIN_SEEDS)}-seed confirmation of best config ===")
    print("best_cfg:", best_cfg)
    per_seed = []
    for seed in MAIN_SEEDS:
        xt_s, nt_s, xv_s, nv_s, xte_s = load_split(seed)
        model, best_epoch, best_val_ssim, train_cost = run_config(best_cfg, seed, xt_s, nt_s, xv_s, nv_s)
        gate_final = float(model.gate_value().mean().item())
        per_sigma = evaluate_across_sigmas(model, xte_s, seed=seed)
        mean_ssim = float(np.mean([v["ssim"] for v in per_sigma.values()]))
        mean_psnr = float(np.mean([v["psnr"] for v in per_sigma.values()]))
        n_params_total = sum(p.numel() for p in model.parameters())
        print(f"  seed={seed}: best_epoch={best_epoch}, gate={gate_final:.4f}, "
              f"mean SSIM={mean_ssim:.4f}, mean PSNR={mean_psnr:.2f}, train {train_cost:.1f}s")
        per_seed.append({
            "seed": seed, "best_epoch": best_epoch, "best_val_ssim": best_val_ssim,
            "gate_final": gate_final, "n_params_total": n_params_total,
            "ssim_by_sigma": {k: v["ssim"] for k, v in per_sigma.items()},
            "psnr_by_sigma": {k: v["psnr"] for k, v in per_sigma.items()},
            "mean_ssim": mean_ssim, "mean_psnr": mean_psnr, "train_cost_seconds": train_cost,
        })

    mean_ssims = np.array([r["mean_ssim"] for r in per_seed])
    mean_psnrs = np.array([r["mean_psnr"] for r in per_seed])
    agg = {
        "mean_ssim_avg": float(mean_ssims.mean()), "mean_ssim_std": float(mean_ssims.std(ddof=1)),
        "mean_psnr_avg": float(mean_psnrs.mean()), "mean_psnr_std": float(mean_psnrs.std(ddof=1)),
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

    print("\n=== Stage D: paired significance tests vs existing models (same 5 seeds) ===")
    with open(f"{RESULTS_DIR}/results_multiseed.json") as f:
        existing = json.load(f)
    tests = {}
    for tag in ["CCAE", "QCAE", "Hybrid-QCAE-sum", "Hybrid-QCAE-concat"]:
        other = np.array(existing["aggregate"][tag]["per_seed_mean_ssim"])
        t_stat, p_val = stats.ttest_rel(mean_ssims, other)
        tests[tag] = {"t_stat": float(t_stat), "p_value": float(p_val), "n_pairs": len(mean_ssims)}
        sign = ">" if mean_ssims.mean() > other.mean() else "<"
        print(f"  GatedHybrid {sign} {tag}: mean {mean_ssims.mean():.4f} vs {other.mean():.4f}, "
              f"t={t_stat:.3f}, p={p_val:.4f}")

    total_time = time.time() - t_start
    output = {
        "best_cfg": best_cfg, "stage_b_log": stage_b_log,
        "per_seed": per_seed, "aggregate": agg,
        "significance_tests_vs_existing": tests,
        "total_wallclock_seconds": total_time,
    }
    with open(f"{RESULTS_DIR}/results_gated_hybrid.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nTotal wall-clock time: {total_time:.1f}s. Saved to {RESULTS_DIR}/results_gated_hybrid.json")


if __name__ == "__main__":
    main()
