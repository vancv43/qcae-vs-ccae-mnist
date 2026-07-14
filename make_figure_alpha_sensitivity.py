"""Figure 7: validation SSIM vs fusion weight alpha, from the leak-free sweep
in results/results_multiseed.json (real numbers only)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("results/results_multiseed.json") as f:
    R = json.load(f)

sweep = R["alpha_sweep"]
best_alpha = R["best_alpha"]
alphas = sorted(float(v["alpha"]) for v in sweep.values())
val_ssim = [sweep[str(a)]["best_val_ssim"] if str(a) in sweep else None for a in alphas]
# keys in json may be stringified floats like "0.0"; match robustly
def get(a):
    for k, v in sweep.items():
        if abs(v["alpha"] - a) < 1e-9:
            return v
    raise KeyError(a)

val_ssim = [get(a)["best_val_ssim"] for a in alphas]
test_ssim = [get(a)["test_mean_ssim"] for a in alphas]

plt.figure(figsize=(5.2, 3.6))
plt.plot(alphas, val_ssim, "o-", color="tab:green", label="Validation SSIM (selection criterion)")
plt.plot(alphas, test_ssim, "s--", color="tab:gray", label="Test mean SSIM (not used for selection)")
best_val = get(best_alpha)["best_val_ssim"]
plt.scatter([best_alpha], [best_val], color="black", zorder=5, s=60, marker="*", label=f"selected alpha={best_alpha}")
plt.xlabel("Fusion weight alpha")
plt.ylabel("SSIM (sigma=0.5)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("figures/alpha_sensitivity.png", dpi=300)
print("Saved figures/alpha_sensitivity.png ; best_alpha =", best_alpha)
