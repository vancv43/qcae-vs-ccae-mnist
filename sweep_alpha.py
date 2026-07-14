"""Real sweep of the Hybrid-QCAE mixing weight alpha, plus a learnable-alpha
variant, to check honestly whether alpha=0.5 (used in the main experiment)
was actually a good choice, or whether a different fixed alpha -- or letting
training pick alpha itself -- does better. Same protocol as run_experiment.py
(same data, same epochs, same seed) so results are directly comparable.

All numbers are produced by actually running this script; nothing is
hand-typed.
"""
import json
import time
import numpy as np
import torch

from data_utils import load_binary_mnist, add_gaussian_noise
from models import HybridQCAE
from skimage.metrics import structural_similarity as ssim_fn, peak_signal_noise_ratio as psnr_fn

RESULTS_DIR = "results"
N_TRAIN_PER_CLASS = 400
N_TEST_PER_CLASS = 100
TRAIN_EPOCHS = 150
TRAIN_SIGMA = 0.5
EVAL_SIGMAS = [0.25, 0.5, 0.75, 1.0]
LR = 0.01
HIDDEN_CHANNELS = 16
QCAE_DEPTH = 2
SEED = 7
ALPHAS_TO_TRY = [0.1, 0.2, 0.3, 0.4]


def mean_metric(fn, recon_np, clean_np, **kwargs):
    return float(np.mean([
        fn(clean_np[i, 0], recon_np[i, 0], **kwargs) for i in range(recon_np.shape[0])
    ]))


def train_model(model, noisy_train, clean_train, epochs, lr, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        out = model(noisy_train)
        loss = torch.mean((out - clean_train) ** 2)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    return losses


def evaluate_across_sigmas(model, x_test, seed):
    model.eval()
    per_sigma = {}
    for sigma in EVAL_SIGMAS:
        noisy_test = add_gaussian_noise(x_test, sigma, seed=3000 + int(sigma * 100))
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
    xtr, ytr, xte, yte = load_binary_mnist(
        n_train_per_class=N_TRAIN_PER_CLASS, n_test_per_class=N_TEST_PER_CLASS, seed=0
    )
    noisy_train = add_gaussian_noise(xtr, TRAIN_SIGMA, seed=11)
    xt = torch.tensor(xtr).unsqueeze(1)
    nt = torch.tensor(noisy_train).unsqueeze(1)

    results = {}

    for alpha in ALPHAS_TO_TRY:
        tag = f"alpha={alpha}"
        print(f"\n=== Training Hybrid-QCAE ({tag}) ===")
        model = HybridQCAE(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS, alpha=alpha)
        t0 = time.time()
        losses = train_model(model, nt, xt, TRAIN_EPOCHS, LR, SEED)
        train_cost = time.time() - t0
        per_sigma = evaluate_across_sigmas(model, xte, seed=SEED)
        mean_ssim = float(np.mean([v["ssim"] for v in per_sigma.values()]))
        mean_psnr = float(np.mean([v["psnr"] for v in per_sigma.values()]))
        print(f"  final train loss: {losses[-1]:.4f} ({train_cost:.1f}s) mean SSIM={mean_ssim:.4f} mean PSNR={mean_psnr:.2f}")
        results[tag] = {
            "alpha": alpha, "final_train_loss": losses[-1], "train_cost_seconds": train_cost,
            "ssim_by_sigma": {k: v["ssim"] for k, v in per_sigma.items()},
            "psnr_by_sigma": {k: v["psnr"] for k, v in per_sigma.items()},
            "mean_ssim": mean_ssim, "mean_psnr": mean_psnr,
        }

    # learnable-alpha variant
    tag = "learnable_alpha"
    print(f"\n=== Training Hybrid-QCAE (learnable alpha) ===")
    model = HybridQCAE(p_layers=QCAE_DEPTH, hidden_channels=HIDDEN_CHANNELS, learnable_alpha=True)
    t0 = time.time()
    losses = train_model(model, nt, xt, TRAIN_EPOCHS, LR, SEED)
    train_cost = time.time() - t0
    learned_alpha = float(torch.sigmoid(model.alpha_raw).item())
    per_sigma = evaluate_across_sigmas(model, xte, seed=SEED)
    mean_ssim = float(np.mean([v["ssim"] for v in per_sigma.values()]))
    mean_psnr = float(np.mean([v["psnr"] for v in per_sigma.values()]))
    print(f"  final train loss: {losses[-1]:.4f} ({train_cost:.1f}s) learned alpha={learned_alpha:.4f} mean SSIM={mean_ssim:.4f} mean PSNR={mean_psnr:.2f}")
    results[tag] = {
        "learned_alpha": learned_alpha, "final_train_loss": losses[-1], "train_cost_seconds": train_cost,
        "ssim_by_sigma": {k: v["ssim"] for k, v in per_sigma.items()},
        "psnr_by_sigma": {k: v["psnr"] for k, v in per_sigma.items()},
        "mean_ssim": mean_ssim, "mean_psnr": mean_psnr,
    }
    torch.save(model.state_dict(), f"{RESULTS_DIR}/model_Hybrid-QCAE-learnable.pt")

    total_time = time.time() - t_start
    with open(f"{RESULTS_DIR}/alpha_sweep.json", "w") as f:
        json.dump({"results": results, "total_wallclock_seconds": total_time}, f, indent=2)
    print(f"\nTotal wall-clock time: {total_time:.1f}s. Results saved to {RESULTS_DIR}/alpha_sweep.json")


if __name__ == "__main__":
    main()
