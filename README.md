# ScalarTensor_Bench

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25403387.svg)](https://doi.org/10.5281/zenodo.25403387)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Reproducibility: Auditor Gate](https://img.shields.io/badge/Auditor%20Gate-PASS%20(8%2F8%20Gates)-009E73.svg)](results/AUDIT_RECEIPT.json)

**A 100% Reproducible Synthetic Proof-of-Concept Benchmark for the Scalar-Tensor Barrier Hypothesis in Multimodal Dermatology AI**

*Author: Khaled Alazab ([ORCID: 0009-0009-1978-7644](https://orcid.org/0009-0009-1978-7644)) · Repository: [github.com/KH3aled/ScalarTensor-Bench](https://github.com/KH3aled/ScalarTensor-Bench)*

---

## Headline Empirical Finding (Factorial Ablation at `D_img = 2048`, `D_gen = 68`)

In our controlled **Synthetic Proof-of-Concept** cohort (`640` patients, `1,942` lesions, `5 seeds × 5 patient-grouped GroupKFold splits`, `0` patient leakage), escalating visual embedding dimensionality from `D_img = 64` (`0.94:1`) to `D_img = 2048` (`30.12:1`) induces severe visual gradient dominance (`‖∇_img‖₂ / ‖∇_gen‖₂ = 7.37×`) under naive end-to-end concatenation (`NaiveConcatFusion`), collapsing permutation genomic ΔAUROC to `0.0191` and leaving an `FST I–II` vs `FST V–VI` equity gap of `+0.0973` (`FAIL > 0.05`).

Crucially, our **6-variant factorial ablation** reveals that **balanced gradient scaling—not attention gating or Multimodal Orthogonalisation (MMO) alone—is the primary driver of recovery**:

- **`GradScale_Only`** achieves **`0.7838` AUROC** (`95% CI [0.7603, 0.8064]`), **`+0.0636` over `TwoStageCascade` (`0.7202`)** and **`+0.0996` over `NaiveConcatFusion` (`0.6842`)**, the lowest Brier calibration error (**`0.1870`**), unity gradient parity (**`1.00×`**), and near-zero skin-tone equity gap (**`-0.0005`**, `PASS ≤ 0.05`).
- Without gradient scaling, `MMO_Only` (`0.6809`, `6.41×`), `AttentionGate_Only` (`0.7322`, `3.75×`), and `AttentionGatedMMO_NoGradScale` (`0.7316`, `3.77×`) all remain bottlenecked by visual gradient dominance and **fail** the `≤ 0.05` equity threshold (`+0.0688` to `+0.0918`).
- **`AttentionGatedMMO_Full`** (`0.7668` AUROC, Brier `0.1929`, equity gap `-0.0311` `PASS`) maximizes explicit permutation genomic utilization (**`0.1757`**) while preserving balanced gradients (`1.00×`).

### Key Figures

![Figure 1 — Gradient Dominance Curves Across D_img Sweep](figures/fig1_gradient_dominance_curves.png)

![Figure 3 — Head-to-Head Model Comparison at Clinical Scale (D_img = 2048)](figures/fig3_model_comparison_ci.png)

![Figure 5 — 6-Variant Factorial Ablation at D_img = 2048](figures/fig5_factorial_ablation.png)

---

## Summary Benchmark Results (`D_img = 2048`, `D_gen = 68`)

| Model / Ablation Variant | AUROC | 95% Bootstrap CI | Brier | Perm Genomic ΔAUROC | Grad Ratio | FST I–II | FST V–VI | Equity Gap | `|Gap| ≤ 0.05` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `ImageOnlyNet` | 0.6641 | [0.6372, 0.6897] | 0.2771 | 0.0000 | N/A | 0.6845 | 0.5834 | +0.1011 | FAIL |
| `TwoStageCascade` (Sec. 5.4.3 Control) | 0.7202 | [0.6960, 0.7452] | 0.2101 | 0.0947 | N/A | 0.7388 | 0.6244 | +0.1144 | FAIL |
| `NaiveConcatFusion` | 0.6842 | [0.6588, 0.7087] | 0.2622 | 0.0191 | 7.37 | 0.6997 | 0.6024 | +0.0973 | FAIL |
| `MMO_Only` | 0.6809 | [0.6478, 0.7105] | 0.2609 | 0.0202 | 6.41 | 0.6977 | 0.6059 | +0.0918 | FAIL |
| `AttentionGate_Only` | 0.7322 | [0.7092, 0.7563] | 0.2223 | 0.0666 | 3.75 | 0.7402 | 0.6714 | +0.0688 | FAIL |
| `AttentionGatedMMO_NoGradScale` | 0.7316 | [0.7083, 0.7565] | 0.2223 | 0.0657 | 3.77 | 0.7402 | 0.6695 | +0.0707 | FAIL |
| `AttentionGatedMMO_Full` | 0.7668 | [0.7388, 0.7915] | 0.1929 | 0.1757 | 1.00 | 0.7477 | 0.7788 | -0.0311 | PASS |
| **`GradScale_Only`** | **0.7838** | **[0.7603, 0.8064]** | **0.1870** | **0.1605** | **1.00** | **0.7716** | **0.7721** | **-0.0005** | **PASS** |

> **Scope Note (Synthetic Proof-of-Concept):** Because no public dermoscopy dataset currently links skin-lesion photographs with germline SNP genotypes, this benchmark evaluates a calibrated synthetic cohort (`src/data_generator.py`) to isolate optimization dynamics without confounding recruitment bias. Drop-in schema adapter [`src/isic_adapter.py`](src/isic_adapter.py) is provided for external ISIC / HAM10000 / DDI + germline validation once linked cohorts are available.

---

## Architecture & Reproducibility Guarantees

- **Zero `torch` / Zero `sklearn` / Zero CUDA Dependencies:** Every neural network, smooth SVD nuclear-norm MMO loss (`Braman et al., 2021`), genomic sigmoid gate (`Chen et al., 2022`), damped Newton-Raphson IRLS logistic regression, tie-aware Mann–Whitney U AUROC, Brier score, and patient-level `GroupKFold` splitter is implemented in pure vectorized float64 **NumPy**.
- **Exact Analytical Backpropagation:** Verified against central finite differences (`max_rel_error = 6.965e-07` on core models; `1.292e-06` on ablation models; strict `< 1e-5` gate).
- **Independent Post-Hoc Auditor Gate (`src/auditor_gate.py`):** Emits [`results/AUDIT_RECEIPT.json`](results/AUDIT_RECEIPT.json) verifying 8 independent gates (zero patient leakage across 75 splits, analytical gradcheck, verbatim numerical reconciliation of `results/SUMMARY_REPORT.md` and `paper/preprint_draft.md` against JSON outputs, factorial ablation integrity, artifact completeness, zero banned dependencies, and exact NumPy primitive unit tests) plus SHA-256 hashes of all 18 artifacts.

---

## Quickstart

Install dependencies via your Python interpreter (`python -m pip` avoids unsigned `.exe` wrapper issues on Windows 11):

```bash
python -m pip install -r requirements.txt
```

Run the full reproducible pipeline from the repository root:

```bash
# 1. Run full 5-seed x 5-fold D_img sweep (64, 512, 2048)
python src/experiment_runner.py

# 2. Generate publication-grade 300-DPI Figures 1-4
python src/plot_figures.py

# 3. Run 6-variant factorial ablation at D_img = 2048 + Figure 5 + manuscript sync
python src/ablation_study.py

# 4. Run Independent Post-Hoc Auditor Gate (writes results/AUDIT_RECEIPT.json)
python src/auditor_gate.py
```

---

## Repository Structure

```text
ScalarTensor_Bench/
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── requirements.txt
├── src/
│   ├── backend.py
│   ├── data_generator.py
│   ├── isic_adapter.py
│   ├── models.py
│   ├── experiment_runner.py
│   ├── ablation_study.py
│   ├── plot_figures.py
│   └── auditor_gate.py
├── results/
│   ├── metrics.json
│   ├── ablation_metrics.json
│   ├── epoch_gradients.csv
│   ├── SUMMARY_REPORT.md
│   └── AUDIT_RECEIPT.json
├── figures/
│   ├── fig1_gradient_dominance_curves.png
│   ├── fig2_asymmetry_sweep.png
│   ├── fig3_model_comparison_ci.png
│   ├── fig4_equity_subgroup_audit.png
│   └── fig5_factorial_ablation.png
└── paper/
    └── preprint_draft.md
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

> Alazab, K. (2026). *ScalarTensor_Bench: A Reproducible Synthetic Proof-of-Concept Benchmark for the Scalar-Tensor Barrier Hypothesis in Multimodal Dermatology AI* (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25403387
