# ScalarTensor_Bench — Verified Experimental Summary Report

- **Benchmark Version:** `1.0.0`
- **Compute Backend:** `numpy_analytical` (PyTorch available: `False`)
- **Cohort:** 640 patients, 1942 lesions (`D_gen = 68` germline SNPs + PRS; malignancy prevalence = `0.4253`)
- **Subgroups (lesions):** FST I-II = 1217, FST III-IV = 481, FST V-VI = 244
- **Protocol:** 5 seeds x 5-fold `GroupKFold (patient_id)` across `D_img` in `[64, 512, 2048]`
- **Patient Leakage Audit:** `all_splits_zero_leakage = True` (0 overlaps across 75 train/test splits)
- **Analytical Gradcheck:** `all_passed = True` (threshold `< 1e-5`, max relative error = `6.965e-07`)

## Head-to-Head Benchmark Table (All `D_img` Dimensionality Regimes)

| D_img | Ratio (D_img/D_gen) | Model | AUROC | 95% CI | Brier | Perm Genomic ΔAUROC | Grad Ratio (||∇_img||/||∇_gen||) | FST I-II | FST III-IV | FST V-VI | Equity Gap (I-II − V-VI) | Gap ≤ 0.05 |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | 0.94 | ImageOnlyNet | 0.6892 | [0.6658, 0.7115] | 0.2196 | 0.0000 | N/A | 0.7185 | 0.6524 | 0.6071 | 0.1113 | FAIL |
| 64 | 0.94 | TwoStageCascade | 0.7307 | [0.7089, 0.7531] | 0.2064 | 0.0848 | N/A | 0.7562 | 0.7012 | 0.6375 | 0.1187 | FAIL |
| 64 | 0.94 | NaiveConcatFusion | 0.7778 | [0.7554, 0.7989] | 0.1889 | 0.1432 | 0.92 | 0.7721 | 0.7906 | 0.7707 | 0.0014 | PASS |
| 64 | 0.94 | AttentionGatedMMO | 0.7662 | [0.7416, 0.7901] | 0.1948 | 0.1605 | 1.00 | 0.7532 | 0.7878 | 0.7771 | -0.0239 | PASS |
| 512 | 7.53 | ImageOnlyNet | 0.6453 | [0.6188, 0.6708] | 0.2798 | 0.0000 | N/A | 0.6682 | 0.6212 | 0.5598 | 0.1083 | FAIL |
| 512 | 7.53 | TwoStageCascade | 0.7019 | [0.6744, 0.7250] | 0.2150 | 0.0969 | N/A | 0.7217 | 0.6892 | 0.5984 | 0.1234 | FAIL |
| 512 | 7.53 | NaiveConcatFusion | 0.7177 | [0.6935, 0.7431] | 0.2371 | 0.0749 | 3.76 | 0.7257 | 0.7234 | 0.6593 | 0.0665 | FAIL |
| 512 | 7.53 | AttentionGatedMMO | 0.7814 | [0.7578, 0.8034] | 0.1875 | 0.1674 | 1.00 | 0.7683 | 0.8093 | 0.7859 | -0.0176 | PASS |
| 2048 | 30.12 | ImageOnlyNet | 0.6641 | [0.6372, 0.6897] | 0.2771 | 0.0000 | N/A | 0.6845 | 0.6435 | 0.5834 | 0.1011 | FAIL |
| 2048 | 30.12 | TwoStageCascade | 0.7202 | [0.6960, 0.7452] | 0.2101 | 0.0947 | N/A | 0.7388 | 0.7066 | 0.6244 | 0.1144 | FAIL |
| 2048 | 30.12 | NaiveConcatFusion | 0.6842 | [0.6588, 0.7087] | 0.2622 | 0.0191 | 7.37 | 0.6997 | 0.6760 | 0.6024 | 0.0973 | FAIL |
| 2048 | 30.12 | AttentionGatedMMO | 0.7668 | [0.7388, 0.7915] | 0.1929 | 0.1757 | 1.00 | 0.7477 | 0.8018 | 0.7788 | -0.0311 | PASS |

## Key Empirical Findings at Clinical Embedding Scale (`D_img = 2048`, `30.12:1` Asymmetry)

1. **Gradient Dominance in Naive Concatenation:** At `D_img = 2048`, `NaiveConcatFusion` exhibits a mean L2 gradient norm ratio of `7.37` (escalating from `0.92` at `D_img = 64`), suppressing permutation genomic ΔAUROC to `0.0191` and yielding only `0.0201` AUROC gain over `ImageOnlyNet`.
2. **Section 5.4.3 Falsification Control (`TwoStageCascade`):** Decoupling vision and scalar PRS via logistic regression achieves AUROC `0.7202` (95% CI `[0.6960, 0.7452]`), confirming modest additive PRS benefit (`perm_genomic_delta_auroc = 0.0947`) while leaving cross-modal interactions and Euro-PRS portability gaps unaddressed (equity gap = `0.1144`).
3. **Candidate Bridge (`AttentionGatedMMO`):** Genomic sigmoid gating with Braman's MMO nuclear-norm loss and balanced gradient scaling restores balanced updates (`grad_norm_ratio = 1.00`), elevates permutation genomic ΔAUROC to `0.1757`, achieves overall AUROC `0.7668` (95% CI `[0.7388, 0.7915]`, Brier `0.1929`), outperforms `ImageOnlyNet` by `+0.1027`, `NaiveConcatFusion` by `+0.0826`, and `TwoStageCascade` by `+0.0466`, and constrains the `FST I-II` vs `FST V-VI` equity gap to `-0.0311` (`|gap| = 0.0311 <= 0.05`).
