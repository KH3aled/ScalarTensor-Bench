# 02 — Verification Rerun Record (ScalarTensor-Bench v1.1.0)

Date: 30 December 2026. Machine: Linux sandbox. Repo inspected read-only: `https://github.com/KH3aled/ScalarTensor-Bench` (HEAD `eaed027`, tag `v1.0.0` at `c34cdd5`, MIT). Local clone: `/workspace/scalartensor-final/repo-inspect/` (untouched original; all work on copies).

## What "verify_key_cell.py" means here

There is **no** `verify_key_cell.py` in the repo (full-tree + git-history listing confirms). The order's expected values `0.7838 / 0.7838 / 0.7483` were therefore interpreted as: rerun the repo's own key cells with its own protocol and compare. `0.7838` is `GradScale_Only` AUROC (appears twice in the order — same cell listed twice). `0.7483` does not exist in `metrics.json`, `ablation_metrics.json`, `SUMMARY_REPORT.md`, or the draft (grep-verified); it is treated as a stale/erroneous expected value and **not** used as a pass criterion. See blocker board B-09.

## Commands run

```bash
git clone https://github.com/KH3aled/ScalarTensor-Bench.git repo-inspect
# code inspection: src/models.py (AblationFusionNet bundle), src/ablation_study.py (protocol)
PYTHONPATH=/workspace/scalartensor-final:/workspace/scalartensor-final/repo-inspect/src \
  python3 /workspace/scalartensor-final/rerun_disentangle.py all
# Auditor Gate on an unmodified copy:
cp -r repo-inspect repo-v110-prep && python3 repo-v110-prep/src/auditor_gate.py
```

Script: `/workspace/scalartensor-final/rerun_disentangle.py` (copied into submission bundle `results/`). Raw log: `/workspace/scalartensor-final/rerun-all.log`. Machine-readable results: `/workspace/scalartensor-final/rerun-results-all.json` → bundle `results/disentangle_rerun.json`.

Protocol (copied from `src/ablation_study.py`): cohort seed 42, `D_img=2048`, `D_gen=68`, 640 patients / 1942 lesions; seeds (42,43,44,45,46) × 5 patient-grouped folds; fold-local standardization; subgroup weights (ablation nets only; Naive unweighted, as in repo); `run_seed = seed*100+fold`; AUROC = mean per-seed OOF AUROC; CI = repo patient-clustered bootstrap. Disentangling subclass `AblationV11` only splits the bundle toggles; equivalence to the original bundle verified by smoke test (identical `img_scale`, `wd_img`, params, fit loss/ratio).

## Verification control — original cells rerun verbatim

| Cell | Published (v1.0.0 JSON/draft) | Rerun 30 Dec 2026 | Match? |
|---|---|---|---|
| NaiveConcatFusion AUROC | 0.6842 | **0.6842** | ✅ exact |
| GradScale_Only AUROC | 0.7838 | **0.7838** | ✅ exact |
| AttentionGatedMMO_Full AUROC | 0.7668 | **0.7668** | ✅ exact |

Full detail (per-seed AUROCs, CIs, Brier, perm Δ, subgroup AUROCs, gaps) reproduces to 4 dp; two CIs differ in the 3rd–4th decimal due to bootstrap resampling on a different platform (`[0.7603,0.8064]` published vs `[0.7612,0.8062]` rerun for GradScale_Only; `[0.6588,0.7087]` vs `[0.6605,0.7106]` for Naive) — expected Monte Carlo variation, point estimates exact. Perm Δ: Naive 0.0191→0.0190, Full 0.1757→0.1767 (permutation-seed/platform rounding; immaterial). **Verdict: PASS — published numbers are computed correctly.**

## Disentangling rerun (new v1.1.0 evidence)

Control for all cells: gate OFF, MMO OFF, `lr=0.016`, base `wd=0.012`, 40 epochs (GradScale_Only hyperparameters).

| Cell | AUROC | 95% CI | Brier | Perm Δ | Raw ratio | Applied | Gap |
|---|---:|---|---:|---:|---:|---:|---:|
| None | 0.6842 | [0.6520, 0.7125] | 0.2649 | 0.0236 | 6.35 | 6.35 | +0.0906 |
| InputScale_only | **0.7886** | [0.7675, 0.8100] | 0.1865 | 0.1483 | 1.06 | 1.06 | +0.0245 |
| GradBalance_only | 0.7189 | [0.6892, 0.7462] | 0.2423 | 0.0617 | 8.47 | 1.00 | +0.0845 |
| WDboost_only | 0.7174 | [0.6880, 0.7495] | 0.2398 | 0.0716 | 10.98 | 10.98 | +0.0624 |
| Input+GradBal | 0.7888 | [0.7680, 0.8105] | 0.1863 | 0.1484 | 1.07 | 1.00 | +0.0241 |
| FullBundle replica | 0.7838 | [0.7612, 0.8062] | 0.1870 | 0.1614 | 1.16 | 1.00 | −0.0005 |

Deltas vs control: Input **+0.1044**, GradBal **+0.0347**, WDboost **+0.0332**, Input+GradBal vs Input **+0.0002**. Per-seed AUROCs: Input [0.7922, 0.7901, 0.7894, 0.7873, 0.7838]; GradBal [0.7046, 0.7196, 0.7296, 0.7154, 0.7255]; FullBundle [0.7897, 0.7866, 0.7813, 0.7832, 0.7782] (identical to original GradScale_Only per-seed — replica check).

## Auditor Gate (independent re-audit)

`python3 src/auditor_gate.py` on an unmodified copy: **PASS 8/8** (zero leakage 75 splits/0 overlaps; gradcheck PASS max rel err 2.785e-07 on this platform vs 6.965e-07 originally; both reconciliations PASS, 0 unmatched numbers; ablation integrity PASS; artifacts PASS; zero banned deps PASS; NumPy primitives PASS). Receipt regenerated only in the copy (`repo-v110-prep/results/AUDIT_RECEIPT.json`); original untouched.

## Errors / limits

No runtime errors. Bootstrap CIs vary slightly by platform (noted above). No difference-CIs computed (see manuscript §5.7) — KH may request paired-bootstrap difference CIs as an optional strengthening before submission.
