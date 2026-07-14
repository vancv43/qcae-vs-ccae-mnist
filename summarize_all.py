import json
import numpy as np

ms = json.load(open("results/results_multiseed.json"))
fm = json.load(open("results/results_fusion_mlp.json"))
gh = json.load(open("results/results_gated_hybrid_v2.json"))

rows = []

agg = ms["aggregate"]
for tag in ["CCAE", "QCAE", "Hybrid-QCAE-concat", "Hybrid-QCAE-sum"]:
    a = agg[tag]
    rows.append(dict(
        name=tag, ssim=a["mean_ssim_avg"], ssim_std=a["mean_ssim_std"],
        psnr=a["mean_psnr_avg"], psnr_std=a["mean_psnr_std"],
        train_s=a["train_cost_seconds_mean"], infer_ms=a["inference_ms_mean"],
        params=a["n_params_total"],
    ))

a = fm["aggregate"]
ssim_arr = np.array(a["per_seed_mean_ssim"])
rows.append(dict(
    name="Hybrid-QCAE-FusionMLP", ssim=a["mean_ssim_avg"], ssim_std=a["mean_ssim_std"],
    psnr=a["mean_psnr_avg"], psnr_std=a.get("mean_psnr_std", float("nan")),
    train_s=float("nan"), infer_ms=float("nan"), params=float("nan"),
))

a = gh["aggregate"]
rows.append(dict(
    name="Hybrid-QCAE-GatedResidual", ssim=a["mean_ssim_avg"], ssim_std=a["mean_ssim_std"],
    psnr=a["mean_psnr_avg"], psnr_std=a["mean_psnr_std"],
    train_s=a["train_cost_seconds_mean"], infer_ms=a["inference_ms_mean"],
    params=a["n_params_total"],
))

rows.sort(key=lambda r: -r["ssim"])

print(f"{'Model':<28}{'Mean SSIM':<18}{'Mean PSNR':<16}{'Train(s)':<10}{'Infer(ms)':<10}{'Params':<10}")
for r in rows:
    ssim_s = f"{r['ssim']:.4f} +/- {r['ssim_std']:.4f}"
    psnr_s = f"{r['psnr']:.2f} +/- {r['psnr_std']:.2f}" if r["psnr_std"] == r["psnr_std"] else f"{r['psnr']:.2f}"
    train_s = f"{r['train_s']:.1f}" if r["train_s"] == r["train_s"] else "-"
    infer_s = f"{r['infer_ms']:.2f}" if r["infer_ms"] == r["infer_ms"] else "-"
    params_s = f"{int(r['params'])}" if r["params"] == r["params"] else "-"
    print(f"{r['name']:<28}{ssim_s:<18}{psnr_s:<16}{train_s:<10}{infer_s:<10}{params_s:<10}")

print("\n=== paired significance vs CCAE and vs Hybrid-QCAE-sum ===")
ccae_seeds = np.array(agg["CCAE"]["per_seed_mean_ssim"])
sum_seeds = np.array(agg["Hybrid-QCAE-sum"]["per_seed_mean_ssim"])
from scipy import stats
for tag, seeds in [("Hybrid-QCAE-concat", np.array(agg["Hybrid-QCAE-concat"]["per_seed_mean_ssim"])),
                    ("Hybrid-QCAE-FusionMLP", np.array(fm["aggregate"]["per_seed_mean_ssim"])),
                    ("Hybrid-QCAE-GatedResidual", np.array(gh["aggregate"]["per_seed_mean_ssim"]))]:
    t1, p1 = stats.ttest_rel(seeds, ccae_seeds)
    t2, p2 = stats.ttest_rel(seeds, sum_seeds)
    print(f"{tag}: vs CCAE t={t1:.2f} p={p1:.4f} | vs Hybrid-sum t={t2:.2f} p={p2:.4f}")
