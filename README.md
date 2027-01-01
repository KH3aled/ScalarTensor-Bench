# ScalarTensor-Bench

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25403386.svg)](https://doi.org/10.5281/zenodo.25403386)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Protocol SHA-256](https://img.shields.io/badge/Protocol-Timestamped%20SHA--256-009E73.svg)](anc/PROTOCOL.sha256)

**Input Scaling, Not Gradient Balancing, Drives Recovery in a Synthetic Image–Genotype Fusion Benchmark**

*Author: Khaled Alazab ([ORCID: 0009-0009-1978-7644](https://orcid.org/0009-0009-1978-7644)) · Repository: [github.com/KH3aled/ScalarTensor-Bench](https://github.com/KH3aled/ScalarTensor-Bench)*

> **Correction Notice (v1.2.0):** Version 1.0.0 ([Zenodo v1.0.0](https://doi.org/10.5281/zenodo.25403387)) attributed multimodal recovery to per-step gradient balancing (`GradScale_Only`) and framed the failure as a *"scalar-tensor barrier"* caused by dimensional asymmetry. Post-release code review showed that the `GradScale_Only` cell bundled six simultaneous changes (input scaling, image weight-decay boost, gradient balancing, group reweighting, training length/LR, and genotype width). We **withdraw** the v1.0.0 claims regarding gradient balancing, dimensional asymmetry, and skin-tone parity, and **retire** the term *"scalar-tensor barrier"*. All data are synthetic proof-of-concept simulations; no clinical validation is claimed.

---

## Headline Empirical Finding (20-Cohort $2^4$ Factorial Experiment, `D_img = 2048`, `D_gen = 68`)

Across **20 newly simulated cohorts** (`seeds 1001–1020`, strict patient-grouped 5-fold CV, pre-specified decision rule in [`anc/PROTOCOL.md`](anc/PROTOCOL.md)), separating the four bundled factors (**B** gradient balancing, **S** input scaling by $r^{-1/2} = \sqrt{D_\mathrm{gen}/D_\mathrm{img}}$, **D** image weight-decay multiplier, **W** Fitzpatrick-group reweighting) establishes that **input scaling—acting as an implicit branch-specific learning rate—drives recovery, not gradient balancing**:

- **Input scaling alone (`S`)** raises AUROC from **`0.678` (`Naive`) to `0.790`** — a gain of **`+0.112`** (95% CI `[0.106, 0.118]`), outperforming both the full 4-factor bundle (`0.764`, `+0.086`) and late fusion (`0.747`).
- **Gradient balancing alone (`B`)** gains only **`+0.033`** (`0.711` AUROC) despite forcing an applied gradient-norm ratio of `1.00`. Once inputs are scaled (`B + S`), gradient balancing adds **`0.000`** (`0.790` vs `0.790`); removing `B` from the full bundle costs **`0.000`**.
- **Mechanism:** For a linear first layer under momentum SGD, scaling the image input by $c = r^{-1/2}$ is algebraically equivalent to scaling initial image weights by $c$, lowering the image-weight learning rate by $c^2 = D_\mathrm{gen}/D_\mathrm{img} = 1/30.12$, and scaling coupled decay by $r$ (with bias unscaled). Separating input norm from dimension shows **input norm, not dimension**, produces the collapse.
- **Baselines & Skin-Tone Gap:** At the original unscaled settings, `Naive` (`0.678`) underperforms genotype-only logistic regression (`0.690`). The reported closing of the FST I–II vs V–VI gap is largely built into the simulator's assumed group coefficients, and group reweighting (`W`) narrowed the gap mainly by levelling down FST I–II (`0.795 → 0.774`) rather than improving FST V–VI (`0.759 → 0.758`).

---

## Summary Results (Primary 20-Cohort Stage, `D_img = 2048`, `D_gen = 68`)

Full 26-row table in [`paper/arxiv/table_main.tex`](paper/arxiv/table_main.tex) and [`anc/results/table_B_means.csv`](anc/results/table_B_means.csv):

| Model / Factor Cell | AUROC (Mean ± 95% CI) | Brier | Perm. Gen. | Perm. Img. | Raw Grad Ratio | FST I–II | FST V–VI | Gap (I–II − V–VI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Image only (MLP)` | 0.653 ± 0.006 | 0.283 | — | 0.153 | — | 0.682 | 0.544 | 0.138 |
| `Genotype only (logistic)` | 0.690 ± 0.007 | 0.219 | 0.195 | — | — | 0.665 | 0.761 | −0.096 |
| `Late fusion, 68 SNPs` | 0.747 ± 0.006 | 0.199 | 0.151 | 0.101 | — | 0.747 | 0.741 | 0.006 |
| `None (naive)` | 0.678 ± 0.006 | 0.267 | 0.020 | 0.158 | 6.32 | 0.702 | 0.579 | 0.123 |
| `B` (gradient balancing only) | 0.711 ± 0.005 | 0.245 | 0.055 | 0.160 | 8.48 | 0.728 | 0.640 | 0.088 |
| **`S` (input scaling only)** | **0.790 ± 0.005** | **0.184** | **0.144** | **0.155** | **0.97** | **0.795** | **0.759** | **0.036** |
| `B + S` | 0.790 ± 0.005 | 0.184 | 0.144 | 0.155 | 0.97 | 0.795 | 0.759 | 0.036 |
| `B + S + D + W` (v1.0.0 bundle) | 0.764 ± 0.005 | 0.193 | 0.174 | 0.098 | 1.12 | 0.759 | 0.773 | −0.014 |
| `Gate` (without S) | 0.726 ± 0.005 | 0.230 | 0.068 | 0.162 | 3.65 | 0.741 | 0.665 | 0.077 |
| `MMO` (without S) | 0.677 ± 0.006 | 0.268 | 0.020 | 0.158 | 6.22 | 0.701 | 0.579 | 0.123 |

---

## Manuscript, Protocol & Verification Files

- **Corrected LaTeX Manuscript (v1.2.0):** [`paper/arxiv/main.tex`](paper/arxiv/main.tex) (with [`table_main.tex`](paper/arxiv/table_main.tex), [`numbers.tex`](paper/arxiv/numbers.tex), [`refs.bib`](paper/arxiv/refs.bib), [`main.bbl`](paper/arxiv/main.bbl), and vector figures `fig1_factorial.pdf`–`fig3_groups.pdf`)
- **Pre-Specified Decision Rule & Hash:** [`anc/PROTOCOL.md`](anc/PROTOCOL.md) · [`anc/PROTOCOL.sha256`](anc/PROTOCOL.sha256)
- **Fast Key-Cell Verification (~93 s on CPU):** [`anc/src/verify_key_cell.py`](anc/src/verify_key_cell.py) — locally verified on Windows 11 Pro (Python 3.12.10, NumPy 2.5.5): `all on = 0.7838`, `balancing off = 0.7838`, `input scaling off = 0.7483`.
- **Full 20-Cohort Corrective Suite & OOF Arrays:** [`anc/src/corrective_ablation.py`](anc/src/corrective_ablation.py), [`anc/results/summary.json`](anc/results/summary.json), [`anc/results/table_B_means.csv`](anc/results/table_B_means.csv), and `anc/results/corrective_{A..D}_oof.npz`.
- **Historical Audit Trail (Preserved Unchanged):** `src/`, `results/`, `figures/fig1..fig5`, `paper/preprint_draft.md` (v1.0.0), and `paper/preprint_v1.1.0.md` (v1.1.0 single-cohort disentangling rerun).

---

## Quickstart

Install dependencies via your Python interpreter (`python -m pip` avoids unsigned `.exe` wrapper issues on Windows 11):

```bash
python -m pip install -r requirements.txt
```

Run the fast local key-cell verification (~93 s, pure float64 NumPy, zero `torch`/`sklearn`/CUDA dependencies):

```bash
python anc/src/verify_key_cell.py
```

Run the full 20-cohort corrective benchmark suite (see [`anc/README.md`](anc/README.md)):

```bash
python anc/src/test_factor_net.py
python anc/src/corrective_ablation.py
python anc/src/analyse.py
```

---

## License & Citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
