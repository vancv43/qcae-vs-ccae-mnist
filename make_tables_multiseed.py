"""Read results/results_multiseed.json and print ready-to-paste LaTeX table
rows, so that every number in the manuscript's Table 4 and Table 5 is copied
mechanically from the real results file rather than hand-transcribed."""
import json

with open("results/results_multiseed.json") as f:
    R = json.load(f)

agg = R["aggregate"]
tests = R["significance_tests"]
tags = ["CCAE", "QCAE", "Hybrid-QCAE-concat", "Hybrid-QCAE-sum"]
sigmas = R["config"]["eval_sigmas"]

print("=== best_alpha (from leak-free validation sweep) ===")
print(R["best_alpha"])

print("\n=== alpha sweep (validation SSIM), for Figure 7 ===")
for k, v in R["alpha_sweep"].items():
    print(f"alpha={v['alpha']:<4} best_val_ssim={v['best_val_ssim']:.4f}  test_mean_ssim={v['test_mean_ssim']:.4f}")

print("\n=== Table 4: main quantitative results (mean +/- std over 5 seeds) ===")
for tag in tags:
    a = agg[tag]
    bold = tag == "Hybrid-QCAE-sum"
    name = r"\textbf{Hybrid-QCAE-sum (Ours)}" if bold else tag
    def b(s):
        return r"\textbf{%s}" % s if bold else s
    ssim_s = b(f"{a['mean_ssim_avg']:.4f} $\\pm$ {a['mean_ssim_std']:.4f}")
    psnr_s = b(f"{a['mean_psnr_avg']:.2f} $\\pm$ {a['mean_psnr_std']:.2f}")
    train_s = b(f"{a['train_cost_seconds_mean']:.1f} $\\pm$ {a['train_cost_seconds_std']:.1f}")
    infer_s = b(f"{a['inference_ms_mean']:.2f} $\\pm$ {a['inference_ms_std']:.2f}")
    print(f"{name} & {ssim_s} & {psnr_s} & {train_s} & {infer_s} \\\\")

print("\n=== paired t-test vs Hybrid-QCAE-sum ===")
for tag, t in tests.items():
    print(f"{tag}: t={t['t_stat']:.3f}, p={t['p_value']:.4f}, n={t['n_pairs']}")

print("\n=== Table 5: ablation, SSIM by sigma (mean +/- std) ===")
for tag in tags:
    a = agg[tag]
    bold = tag == "Hybrid-QCAE-sum"
    name = r"\textbf{Hybrid-QCAE-sum (Ours)}" if bold else tag
    def b(s):
        return r"\textbf{%s}" % s if bold else s
    cells = " & ".join(b(f"{a['ssim_by_sigma_mean'][str(s)]:.4f}$\\pm${a['ssim_by_sigma_std'][str(s)]:.4f}") for s in sigmas)
    mean_cell = b(f"{a['mean_ssim_avg']:.4f}")
    print(f"{name} & {cells} & {mean_cell} \\\\")

print("\n=== Table 5: ablation, PSNR by sigma (mean +/- std) ===")
for tag in tags:
    a = agg[tag]
    bold = tag == "Hybrid-QCAE-sum"
    name = r"\textbf{Hybrid-QCAE-sum (Ours)}" if bold else tag
    def b(s):
        return r"\textbf{%s}" % s if bold else s
    cells = " & ".join(b(f"{a['psnr_by_sigma_mean'][str(s)]:.2f}$\\pm${a['psnr_by_sigma_std'][str(s)]:.2f}") for s in sigmas)
    mean_cell = b(f"{a['mean_psnr_avg']:.2f}")
    print(f"{name} & {cells} & {mean_cell} \\\\")

print("\n=== param counts (for sanity check against Table 2/3) ===")
for tag in tags:
    a = agg[tag]
    print(tag, a["n_params_total"], a["n_params_quantum"])

print("\n=== total wallclock ===")
print(R["total_wallclock_seconds"], "seconds")
