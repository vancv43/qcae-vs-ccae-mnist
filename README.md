# QCAE vs. CCAE: Matched-Capacity Benchmarking of Classical, Quantum, and Hybrid Convolutional Autoencoders for MNIST Image Denoising

Code accompanying the paper *"Matched-Capacity Benchmarking of Classical, Quantum, and Hybrid Convolutional Autoencoders for MNIST Image Denoising"* (Chinda Thorn, Van Van Chau).

## Summary

Does a quantum or hybrid quantum-classical latent space actually improve image denoising over a matched classical autoencoder? This repo tests it directly under a controlled, repeated-seed protocol, comparing:

- **CCAE** — a plain classical convolutional autoencoder
- **QCAE** — a classical encoder/decoder with the latent bottleneck replaced by a small trainable quantum circuit (QAOA-inspired ansatz, simulated from scratch with PyTorch complex tensors for full reproducibility, no Qiskit dependency)
- **Hybrid-QCAE-sum** — a weighted-average fusion of the quantum and classical latents
- **Hybrid-QCAE-concat** — a concatenation-based fusion
- Additional variants explored during the study: a learnable-alpha hybrid, a nonlinear MLP fusion, a gated residual fusion, and an 8-qubit capacity-matched version

**Headline result:** under 5 independent seeds, a validation-only fusion-weight sweep (no leakage), and identical early stopping for every model, QCAE alone is far weaker than CCAE (mean SSIM 0.298 vs. 0.693). Fusing the branches closes most of the gap, but no hybrid variant beats CCAE outright; the gap only becomes statistically significant once the quantum branch is scaled to 8 qubits (0.741 vs. 0.719, p=0.048). A CCAE with its latent simply widened from 4 to 8 numbers (no quantum circuit at all) reaches the best result of the whole study. The code here reproduces every one of these numbers and figures.

## Repository layout

```
.
├── models.py                        # CCAE, QCAE, and all Hybrid-QCAE variants (PyTorch)
├── data_utils.py                    # Binary-MNIST {0,1} loader + Gaussian noise injection
├── run_experiment.py                # First fixed-config comparison (CCAE/QCAE/Hybrid-sum)
├── run_final.py                     # Regularized 4-model comparison, early-stopped
├── sweep_alpha.py                   # Sweep of the Hybrid-QCAE-sum fusion weight alpha
├── test_concat_hybrid.py            # Single-run test of Hybrid-QCAE-concat
├── run_multiseed.py                 # Definitive 5-seed, leak-free protocol (main paper numbers)
├── run_fusion_mlp.py                # Nonlinear MLP-fusion variant, same 5-seed protocol
├── run_gated_hybrid.py              # Gated residual fusion, compound loss (exploratory)
├── run_gated_hybrid_v2.py           # Gated residual fusion, reverted to the standard protocol
├── run_8qubit.py                    # 8-qubit capacity-matched Hybrid-QCAE-sum vs. CCAE
├── regenerate_representative_run.py # Single illustrative run for qualitative figures
├── summarize_all.py                 # Consolidated summary across all result files
├── make_figures.py                  # Figures from results/results.json
├── make_figures_v2.py               # Figures 4/5/6, updated for the leak-free sweep
├── make_figures_final.py            # Figures for the 4-model early-stopped comparison
├── make_figure_alpha_sensitivity.py # Figure 7: validation SSIM vs. alpha
├── make_tables_multiseed.py         # LaTeX table rows from results_multiseed.json
├── results/                         # JSON metrics + trained checkpoints (*.pt) for every run
├── figures/                         # Generated PNG figures used in the manuscript
├── requirements.txt
└── LICENSE
```

Scripts are kept in their original, dated form (not squashed into a single "final" pipeline) so the experimental trail — what was tried, what changed, and why — stays visible and reproducible.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10.

## Data setup

The scripts expect the raw MNIST IDX files (not torchvision's packaged version) under `data/MNIST/`:

```
data/MNIST/train-images-idx3-ubyte/train-images-idx3-ubyte
data/MNIST/train-labels-idx1-ubyte/train-labels-idx1-ubyte
data/MNIST/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte
data/MNIST/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte
```

Download the four `.gz` files from [Yann LeCun's MNIST page](http://yann.lecun.com/exdb/mnist/) (or any mirror), decompress them, and place them at the paths above. The loader also honors an `MNIST_DIR` environment variable if you'd rather point it elsewhere:

```bash
export MNIST_DIR=/path/to/your/MNIST
```

## Reproducing the results

Run from the repository root. Each script writes its metrics to `results/*.json` and (where applicable) a checkpoint to `results/*.pt`.

```bash
# Main paper result: 5-seed, leak-free comparison of CCAE / QCAE / Hybrid-sum / Hybrid-concat
python run_multiseed.py

# 8-qubit capacity-matched follow-up
python run_8qubit.py

# Gated residual fusion variant
python run_gated_hybrid_v2.py

# Nonlinear fusion variant
python run_fusion_mlp.py

# Regenerate figures and LaTeX table rows from the results above
python make_figures_v2.py
python make_figure_alpha_sensitivity.py
python make_tables_multiseed.py
python summarize_all.py
```

`results/` and `figures/` in this repo already contain the outputs from the runs used in the paper, so you can inspect the numbers directly without retraining anything.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{thorn2026qcaevsccae,
  title   = {Matched-Capacity Benchmarking of Classical, Quantum, and Hybrid Convolutional Autoencoders for MNIST Image Denoising},
  author  = {Thorn, Chinda and Van Chau, Van},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
