# Overcoming the Scalar-Tensor Barrier in Multimodal Dermatology AI: A Synthetic Proof-of-Concept Benchmark of Gradient Dominance, Input Scaling, and Skin-Tone Equity

**Author:** Khaled Alazab (ORCID: https://orcid.org/0009-0009-1978-7644)
**Study Type:** Synthetic Proof-of-Concept Computational Benchmark (pre-clinical; no clinical validation is claimed)
**Affiliation:** Independent Clinical AI Researcher (MSc Artificial Intelligence in Healthcare)
**Code and data:** ScalarTensor-Bench v1.0.0, https://github.com/KH3aled/ScalarTensor-Bench, MIT License. Software DOI: 10.5281/zenodo.25403387 (Zenodo record verified live 30 December 2026; see §6).
**Version note:** This is the corrected v1.1.0 manuscript text. It supersedes the v1.0.0 draft in `paper/preprint_draft.md`, which is retained unchanged in the v1.0.0 release for audit history. The correction disentangles three mechanisms that v1.0.0 bundled under one toggle (§5.4). All v1.0.0 headline numbers are preserved and labelled as such; the new disentangling numbers come from an exact-protocol rerun (§5.5).

## Abstract

**Background:** Precision oncology requires integrating germline genetic susceptibility with phenotypic imaging. Whereas chronic kidney disease AI routinely integrates tabular clinical markers with polygenic risk scores (PRS), dermatology remains siloed between image-only dermoscopy networks and tabular genetic models. We previously proposed the *Scalar-Tensor Barrier Hypothesis*: extreme dimensional asymmetry between visual embeddings (`D_img = 2048`) and validated melanoma germline vectors (`D_gen = 68` SNPs; `30.12:1` embedding asymmetry, `2,214:1` at raw pixel input) induces gradient dominance during naive end-to-end fusion, silencing germline information while amplifying skin-tone and ancestry disparities (*double-exclusion shift*).

**Methods (Synthetic Proof-of-Concept):** Because no public dermoscopy dataset currently links skin-lesion images with germline genotypes, we introduce `ScalarTensor-Bench`, a deterministic, controlled synthetic proof-of-concept benchmark (`seed = 42`, 640 patients, 1942 lesions across Fitzpatrick Skin Types `FST I-II`, `FST III-IV`, and `FST V-VI`) enforcing strict patient-level `GroupKFold` splits (0 patient overlaps across 75 splits). We sweep `D_img` across `64`, `512`, and `2048` dimensions paired with `68` germline SNPs and a European-derived scalar PRS across 5 seeds × 5 folds using an analytical-gradient NumPy engine verified against central finite differences (max relative error `6.965e-07` in the v1.0.0 run; `2.785e-07` on independent re-audit), comparing `ImageOnlyNet`, `TwoStageCascade` (score-level logistic fusion falsification control), `NaiveConcatFusion`, and `AttentionGatedMMO` (genomic sigmoid gating `z = sigmoid(W_g h_gen + b_g)`, Braman's Multimodal Orthogonalisation nuclear-norm loss, balanced gradient scaling, and training-fold subgroup weighting), followed by a 6-variant factorial ablation at `D_img = 2048` (v1.0.0) and a disentangling rerun that separates the three components bundled in the v1.0.0 "gradient scaling" toggle (v1.1.0, §5.5).

**Results:** Under naive concatenation, the image-to-genomic L2 gradient norm ratio escalates from `0.92` (`D_img = 64`) to `3.76` (`D_img = 512`) and `7.37` (`D_img = 2048`), driving permutation genomic ΔAUROC down to `0.0191` and leaving an `FST I-II` minus `FST V-VI` equity gap of `0.0973`. At `D_img = 2048`, `TwoStageCascade` reaches AUROC `0.7202` (95% CI `[0.6960, 0.7452]`, equity gap `0.1144`). In the v1.0.0 factorial ablation, the bundled `GradScale_Only` variant achieved the highest overall AUROC `0.7838` (`+0.0996` over `NaiveConcatFusion` `0.6842`), lowest Brier error `0.1870`, and near-zero equity gap `-0.0005`; `AttentionGatedMMO_Full` achieved AUROC `0.7668` (95% CI `[0.7388, 0.7915]`, Brier `0.1929`), permutation genomic ΔAUROC `0.1757`, and equity gap `-0.0311`. The v1.1.0 disentangling rerun (identical seeds, folds, and hyperparameters; §5.5) shows that **dimension-aware input scaling is the main driver** of the bundled gain: input scaling alone reaches AUROC `0.7886` (95% CI `[0.7675, 0.8100]`), **+0.1044** over the matched unscaled control (`0.6842`), whereas **gradient balancing alone reaches only `0.7189`** (95% CI `[0.6892, 0.7462]`), **+0.0347** over control, and adding gradient balancing on top of input scaling changes AUROC by only `+0.0002` (`0.7888`). Input scaling alone also restores the raw gradient ratio to `1.06` without any per-step rebalancing. The visual weight-decay boost alone (`0.7174`) and the full three-component bundle (`0.7838`, exact replica of v1.0.0) confirm that the bundle's effect is carried by input scaling, not by gradient balancing.

**Conclusions:** As a controlled synthetic proof-of-concept, this benchmark demonstrates that dimensional asymmetry alone is sufficient to induce gradient dominance and functional unimodality in naive multimodal dermatology networks. The primary remedy in this synthetic setting is dimension-aware input scaling of the visual branch; per-step gradient balancing provides a smaller additional benefit when input scaling is absent and essentially none when it is present. Gating and MMO loss without scaling remain bottlenecked. This establishes an auditable methodological blueprint (`src/isic_adapter.py`) ready for prospective linked clinical-genomic cohorts. No clinical validation is claimed.

**Keywords:** multimodal AI; dermatology; polygenic risk score; gradient dominance; input scaling; gradient balancing; health equity; reproducible benchmark; synthetic data

## 1. Introduction

Comparative review of AI architectures integrating genome-wide association study (GWAS) data across chronic kidney disease and dermatological malignancies revealed a striking *Maturity Gap*: nephrology possesses validated multi-ancestry polygenic-clinical architectures, whereas dermatology exhibits zero validated end-to-end architectures fusing germline polygenic data with dermoscopic neural networks—even at the contemporary foundation-model frontier. We hypothesized that this asymmetry is structural rather than incidental: when a high-dimensional visual tensor (`224 x 224 x 3 = 150,528` pixels; `2,048` penultimate embedding channels) is naively concatenated with a `68`-SNP germline risk vector, visual gradients dominate backpropagation, starving the genomic subnetwork while compounding European GWAS portability loss and darker-skin dermoscopic domain shift (*double-exclusion shift*). Here we present a **Synthetic Proof-of-Concept** benchmark isolating these exact optimization dynamics under strict zero-leakage auditing.

## 2. Methods

### 2.1 Synthetic Proof-of-Concept Cohort & Zero-Leakage Patient Splitting

To isolate dimensional asymmetry without confounding recruitment bias prior to prospective biobank linkage, we constructed a deterministic synthetic proof-of-concept multi-lesion clinical cohort (`seed = 42`, 640 unique patients, 1942 dermoscopic lesions, malignancy prevalence `0.4253`) stratified across `FST I-II` (1217 lesions), `FST III-IV` (481 lesions), and `FST V-VI` (244 lesions). Each patient carries a `68`-SNP germline vector comprising European-enriched pigmentation loci, trans-ancestry conserved DNA-repair loci with non-linear epistatic interactions, and background variants, alongside a European-derived scalar PRS exhibiting realistic portability attenuation in `FST V-VI`. Lesion visual embeddings are projected into `D_img` in `(64, 512, 2048)` with melanin-contrast attenuation and elevated visual noise in `FST V-VI`. All evaluations enforce strict patient-level `GroupKFold` (`5` folds × `5` seeds; `0` overlapping patients across `75` splits) with fold-local feature standardization.

### 2.2 Architectures, Factorial Ablation, and Analytical Backpropagation Verification

1. **`ImageOnlyNet`**: Unimodal SiLU vision MLP baseline.
2. **`TwoStageCascade` (falsification control)**: Internal patient-grouped out-of-fold image logits combined with scalar PRS via pure-NumPy L2-regularized logistic regression.
3. **`NaiveConcatFusion`**: Direct end-to-end concatenation `[h_img, h_gen]` trained with standard momentum SGD. No input scaling, no gradient balancing.
4. **`AttentionGatedMMO`**: Projects dimension-scaled visual features `h_img` and genomic features `h_gen`, applies a genomic sigmoid gate `z = sigmoid(W_g h_gen + b_g)` yielding `h_gated = z ⊙ h_img`, regularizes cross-modal redundancy via Braman's smooth nuclear-norm Multimodal Orthogonalisation loss `L_MMO = (||H_img||_* + ||H_gen||_* - ||[H_img, H_gen]||_*) / B`, applies geometric-mean balanced gradient scaling between visual and genomic branches, and uses inverse-subgroup-frequency weights computed strictly within each training fold.

All neural layers, SVD nuclear-norm gradients, tie-aware Mann-Whitney U AUROC, Brier calibration, and IRLS logistic regression are implemented analytically in float64 NumPy (zero `sklearn` or `torch` dependencies) and verified via central finite differences (`eps = 1e-6`, max relative error `6.965e-07 < 1e-5` in the v1.0.0 run). To disentangle the individual contributions of gating, MMO loss, and the scaling bundle, we further execute a 6-variant factorial ablation at `D_img = 2048` (v1.0.0, §3.4), and in v1.1.0 a disentangling rerun that separates the bundle into its three components (§5.5).

### 2.3 The scaling bundle — precise definitions (new in v1.1.0)

In v1.0.0 code, `use_grad_scaling=True` in `AblationFusionNet` (and unconditionally in `AttentionGatedMMO`) switched on **three** mechanisms simultaneously:

1. **Dimension-aware input scaling:** `X_img` is multiplied by `c^-1` where `c = sqrt(max(1, D_img/D_gen))`. At `D_img = 2048, D_gen = 68`, `c = 5.488`, so `c^-1 = 0.1822`.
2. **Visual weight-decay boost:** the L2 penalty coefficient on `W_img` is multiplied by `c` (e.g. `0.012 → 0.0659` in `GradScale_Only`; `0.012 → 0.0659` also in `AttentionGatedMMO_Full` at the same base decay).
3. **Per-step gradient balancing:** after each backward pass, image-branch and genomic-branch gradients are rescaled to a common geometric-mean norm (clipped to `[0.1, 10]`), forcing the *applied* ratio to `1.00`.

V1.0.0 ablation labels ("GradScale_Only", "NoGradScale") referred to this bundle as a whole. Section 5.5 reports each component separately. Readers should interpret all v1.0.0 "gradient scaling" language accordingly.

### 2.4 Weight-decay interaction with input scaling (precise statement)

Because the visual input is scaled by `c^-1`, the data-dependent gradient with respect to `W_img` scales by `c^-1`, while the weight-decay gradient `wd_img · W_img` does not pass through the input scaling. In `AblationFusionNet.backward`, `grads["W_img"] = X_img_s^T @ du_img + wd_img · W_img` with `X_img_s = X_img · c^-1`. The loss gradient therefore scales with `c^-1` (equivalently, the effective penalty on the *unscaled-input* parameterisation scales with `c²`). The code additionally sets `wd_img = weight_decay · c` when the bundle is on. Relative to the unscaled-input parameterisation, the combined effect is an effective visual weight-decay multiplier of `c² = 30.12` at `D_img = 2048` (`c = 5.488`). This is a deliberate shrinkage choice, not a neutral rescaling, and it is one reason the bundle must be disentangled (§5.5): part of the bundle's effect is stronger regularisation of the visual weights. The disentangling rerun holds base weight decay fixed (`0.012`) across cells and toggles the `c`-multiplier separately (`WDboost_only`), so the AUROC differences attributed to input scaling and gradient balancing in §5.5 are not confounded by this multiplier.

## 3. Results

### 3.1 Dimensionality Sweep and Head-to-Head Model Comparison

| D_img | Ratio | Model | AUROC | 95% CI | Brier | Perm Genomic ΔAUROC | Grad Ratio | FST I-II | FST III-IV | FST V-VI | Equity Gap | Gap ≤ 0.05 |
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

*Table integrity:* every cell above was reconciled against `results/metrics.json` on 30 December 2026 (12 rows). The v1.0.0 draft table in `paper/preprint_draft.md` is numerically identical to JSON for all 12 rows; no correction to v1.0.0 numbers was needed. (An intermediate working draft of this v1.1.0 text introduced two transcription errors — a duplicated `D_img = 64` row and garbled `D_img = 512` subgroup values — caught by JSON reconciliation and fixed before finalising. The Auditor Gate must still pass on the final LaTeX/PDF build.)

### 3.2 Gradient Dominance and Genomic Starvation

Across the dimensionality sweep, `NaiveConcatFusion` displays monotonic gradient dominance: `||∇_img||_2 / ||∇_gen||_2` rises from `0.92` (`D_img = 64`) to `3.76` (`D_img = 512`) and `7.37` (`D_img = 2048`). Concurrently, its permutation genomic ΔAUROC declines from `0.1432` to `0.0191`, confirming functional collapse toward a unimodal classifier (`NaiveConcatFusion` minus `ImageOnlyNet` = `0.0201` at `D_img = 2048`). `AttentionGatedMMO` holds the *applied* gradient norm ratio near unity (`1.00` at all three scales) while preserving robust genomic contribution (`0.1757` at `D_img = 2048`). Note (v1.1.0): for `AttentionGatedMMO` the *raw* (pre-balancing) ratio at `D_img = 2048` is `0.61` in the rerun (§5.5), because input scaling has already corrected most of the imbalance before balancing is applied; the reported `1.00` is the applied ratio after balancing. See `figures/fig1_gradient_dominance_curves.png` and `figures/fig2_asymmetry_sweep.png`.

### 3.3 Falsification Control and Equity Audit

At `D_img = 2048`, `TwoStageCascade` improves over `ImageOnlyNet` (`0.7202` vs `0.6641`), validating that decoupled score-level PRS fusion avoids gradient starvation. However, because it relies solely on a Euro-derived scalar PRS without cross-modal feature modulation, `AttentionGatedMMO` (`0.7668`, Brier `0.1929`) exceeds `TwoStageCascade` by `+0.0466` AUROC overall and elevates `FST V-VI` AUROC from `0.5834` (`ImageOnlyNet`) and `0.6244` (`TwoStageCascade`) to `0.7788`, closing the `FST I-II` minus `FST V-VI` equity gap to `-0.0311` (`|gap| = 0.0311 <= 0.05`). See `figures/fig3_model_comparison_ci.png` and `figures/fig4_equity_subgroup_audit.png`.

**Methodological Note on Mild `FST V-VI` Advantage Under `AttentionGatedMMO`:** In this synthetic proof-of-concept cohort, `AttentionGatedMMO` attains slightly higher AUROC on `FST V-VI` (`0.7788`) than on `FST I-II` (`0.7477`, signed gap `-0.0311`) because conserved trans-ancestry germline susceptibility pathways carry higher relative biological weight where melanin attenuates pigment-dependent visual cues. Once input scaling (and, in the full model, gradient balancing and training-fold inverse-subgroup weighting) removes visual gradient starvation, `AttentionGatedMMO` fully exploits these conserved 68-SNP pathways whereas unimodal and Euro-PRS baselines cannot. Accordingly, this mild negative gap reflects the calibrated synthetic data-generating process and subgroup reweighting rather than a general claim that darker-skin clinical cohorts will automatically outperform lighter-skin cohorts prior to prospective external validation.

### 3.4 Factorial Ablation at Clinical Embedding Scale (`D_img = 2048`) — v1.0.0 (bundle labels)

| Variant | Gate | MMO | Bundle* | AUROC | 95% CI | Brier | Perm Genomic ΔAUROC | Grad Ratio (applied) | FST I-II | FST III-IV | FST V-VI | Equity Gap | Gap ≤ 0.05 |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| NaiveConcatFusion | OFF | OFF | OFF | 0.6842 | [0.6588, 0.7087] | 0.2622 | 0.0191 | 7.37 | 0.6997 | 0.6760 | 0.6024 | 0.0973 | FAIL |
| AttentionGate_Only | ON | OFF | OFF | 0.7322 | [0.7092, 0.7563] | 0.2223 | 0.0666 | 3.75 | 0.7402 | 0.7431 | 0.6714 | 0.0688 | FAIL |
| MMO_Only | OFF | ON | OFF | 0.6809 | [0.6478, 0.7105] | 0.2609 | 0.0202 | 6.41 | 0.6977 | 0.6739 | 0.6059 | 0.0918 | FAIL |
| GradScale_Only (bundle) | OFF | OFF | ON | 0.7838 | [0.7603, 0.8064] | 0.1870 | 0.1605 | 1.00 | 0.7716 | 0.8143 | 0.7721 | -0.0005 | PASS |
| AttentionGatedMMO_NoGradScale | ON | ON | OFF | 0.7316 | [0.7083, 0.7565] | 0.2223 | 0.0657 | 3.77 | 0.7402 | 0.7422 | 0.6695 | 0.0707 | FAIL |
| AttentionGatedMMO_Full | ON | ON | ON | 0.7668 | [0.7388, 0.7915] | 0.1929 | 0.1757 | 1.00 | 0.7477 | 0.8018 | 0.7788 | -0.0311 | PASS |

\* "Bundle" = input scaling + visual weight-decay boost (×`c`) + per-step gradient balancing (§2.3). V1.0.0 labelled this column "GradScale". Figure 5 (`figures/fig5_factorial_ablation.png`) uses the v1.0.0 labels and must be regenerated or captioned as bundle ablation in the v1.1.0 build (see §6).

Factorial ablation (Figure 5) reveals the following at `D_img = 2048`: without the scaling bundle, `MMO_Only` (AUROC `0.6809`, GradRatio `6.41`), `AttentionGate_Only` (AUROC `0.7322`, GradRatio `3.75`), and `AttentionGatedMMO_NoGradScale` (AUROC `0.7316`, GradRatio `3.77`) all remain partially or severely bottlenecked by visual gradient dominance and fail the `<= 0.05` equity threshold. Enabling the bundle without gate or MMO (`GradScale_Only`, AUROC `0.7838`, `+0.0636` over `TwoStageCascade` `0.7202` and `+0.0996` over `NaiveConcatFusion`) attains the lowest Brier error (`0.1870`) and near-perfect skin-tone parity (`-0.0005`). Adding genomic sigmoid gating and Braman MMO (`AttentionGatedMMO_Full`, AUROC `0.7668`, Brier `0.1929`, delta vs bundle-only = `-0.0170`) further increases explicit permutation genomic utilization (`0.1757` vs `0.1605`) while maintaining equity compliance (`-0.0311`). **V1.0.0 interpreted the bundle effect as an effect of gradient balancing alone; §5.5 shows that interpretation is incorrect — the bundle's gain is carried primarily by input scaling.**

## 4. Discussion, Limitations & Clinical Translation Path

This study provides controlled **Synthetic Proof-of-Concept** empirical evidence for the Scalar-Tensor Barrier Hypothesis under strict patient-grouped cross-validation and an independent cryptographic Auditor Gate (`results/AUDIT_RECEIPT.json`). Its primary limitation is the use of a calibrated synthetic cohort—necessary today because no open dermoscopy archive (ISIC, HAM10000, DDI) releases paired germline SNP genotypes alongside clinical images. To enable immediate external validation once institutional or UK Biobank-linked cohorts become available, `src/isic_adapter.py` provides a schema-validated drop-in adapter preserving identical training, calibration, and equity-audit protocols.

Three further limitations apply specifically to the disentangling claim and must not be overstated:

1. The disentangling cells (§5.5) vary input scaling, weight-decay boost, and gradient balancing independently but hold learning rate, epochs, hidden size, and base weight decay fixed at the `GradScale_Only` values. Interactions with those hyperparameters are not explored.
2. Input scaling and the weight-decay boost are linked through the same constant `c = sqrt(D_img/D_gen)` by construction in the original code; §5.5 separates them experimentally, but a deployment that adopts input scaling should state explicitly whether the `c`-multiplier on visual weight decay is retained (§2.4).
3. All results are on synthetic data with a known data-generating process in which conserved genomic pathways are informative in `FST V-VI`. The equity-gap improvements (§3.3) therefore demonstrate a mechanism, not a clinical equity outcome.

## 5. Additional analyses (v1.1.0)

### 5.4 Weight-decay qualifier

See §2.4 for the precise statement. In brief: loss gradient with respect to `W_img` scales with `c^-1` under input scaling; the code's `wd_img = weight_decay · c` therefore corresponds to an effective `c² = 30.12` multiplier in the unscaled-input parameterisation at `D_img = 2048`. Any statement of the form "gradient balancing alone improves AUROC by X" that relies on the v1.0.0 bundle is invalid without this qualifier, because the bundle simultaneously strengthened visual regularisation.

### 5.5 Disentangling rerun: input scaling vs gradient balancing vs weight-decay boost

**Protocol.** Exact replication of the v1.0.0 ablation protocol (`src/ablation_study.py`): cohort `seed = 42`, `D_img = 2048`, `D_gen = 68`, 640 patients / 1942 lesions; `SEEDS = (42, 43, 44, 45, 46)` × 5 patient-grouped folds; fold-local standardization; subgroup weights for ablation nets; `run_seed = seed*100 + fold`; AUROC = mean of per-seed out-of-fold AUROCs; 95% CI = patient-clustered bootstrap (repo helper, 200 resamples/seed). Disentangling cells use `AblationFusionNet` with gate OFF, MMO OFF, `lr = 0.016`, base `weight_decay = 0.012`, `epochs = 40`, `hidden_dim = 32` (the `GradScale_Only` hyperparameters), toggling only: (I) input scaling `×c^-1`, (W) visual weight-decay `×c`, (G) per-step gradient balancing. The three original cells (`NaiveConcatFusion`, `GradScale_Only`, `AttentionGatedMMO_Full`) were also rerun verbatim as a verification control.

**Verification control (exact reproduction).** Rerun AUROCs match v1.0.0 to 4 decimal places: `NaiveConcatFusion 0.6842`, `GradScale_Only 0.7838`, `AttentionGatedMMO_Full 0.7668`. Per-seed values, CIs, Brier scores, subgroup AUROCs, and equity gaps likewise reproduce (full output in `results/disentangle_rerun.json`). The v1.0.0 numbers are therefore confirmed as computed, not transcribed.

**Disentangling results** (`D_img = 2048`; control = no scaling, same hyperparameters):

| Cell | Input | WD boost | GradBal | AUROC | 95% CI | Brier | Perm Δ | Raw ratio | Applied ratio | Equity gap |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| None (control) | OFF | OFF | OFF | 0.6842 | [0.6520, 0.7125] | 0.2649 | 0.0236 | 6.35 | 6.35 | +0.0906 |
| **InputScale_only** | **ON** | OFF | OFF | **0.7886** | **[0.7675, 0.8100]** | **0.1865** | 0.1483 | **1.06** | 1.06 | +0.0245 |
| GradBalance_only | OFF | OFF | ON | 0.7189 | [0.6892, 0.7462] | 0.2423 | 0.0617 | 8.47 | 1.00 | +0.0845 |
| WDboost_only | OFF | ON | OFF | 0.7174 | [0.6880, 0.7495] | 0.2398 | 0.0716 | 10.98 | 10.98 | +0.0624 |
| Input+GradBal | ON | OFF | ON | 0.7888 | [0.7680, 0.8105] | 0.1863 | 0.1484 | 1.07 | 1.00 | +0.0241 |
| Full bundle (= GradScale_Only) | ON | ON | ON | 0.7838 | [0.7612, 0.8062] | 0.1870 | 0.1614 | 1.16 | 1.00 | -0.0005 |

**Reading.** Input scaling alone: `+0.1044` AUROC over control. Gradient balancing alone: `+0.0347`. Weight-decay boost alone: `+0.0332`. Input scaling + gradient balancing vs input scaling alone: `+0.0002` (no material gain). Full bundle vs input scaling alone: `-0.0048` (AUROC slightly lower; equity gap closer to zero, `-0.0005` vs `+0.0245`, and permutation Δ higher, `0.1614` vs `0.1483`). Mechanistically, input scaling alone already normalises the raw gradient ratio from `6.35` to `1.06`; gradient balancing then has almost nothing left to correct (raw ratio `1.07` with input scaling on). Gradient balancing without input scaling forces the applied ratio to `1.00` but cannot recover the AUROC lost to poorly conditioned visual inputs (raw ratio `8.47`, AUROC `0.7189`, equity gap still failing at `+0.0845`).

**Honest headline (v1.1.0).** *Input scaling is the main driver (+0.104 AUROC over matched control); gradient balancing is smaller (+0.035 alone; ~+0.000 on top of input scaling).* Earlier internal summaries quoted `+0.112` / `+0.033` from preliminary checks; the exact-protocol values above (`+0.1044` / `+0.0347` vs the `0.6842` control; `+0.1044` is also the gain over `NaiveConcatFusion` at the same AUROC by coincidence of the matched control) supersede them. Do not quote the preliminary figures.

### 5.7 Confidence-interval note

An earlier draft contained the statement "−0.0023 with range (−0.0026 to −0.0019)". No such interval exists in `results/metrics.json` or `results/ablation_metrics.json`, and no cell in either table has AUROC `0.7483`. The statement has been **removed** in v1.1.0. All CIs in this manuscript are patient-clustered bootstrap 95% intervals from the JSON outputs (v1.0.0 tables) or the disentangling rerun (§5.5). If a future analysis requires a CI for a *difference* (e.g. InputScale_only minus control), it must be computed by patient-clustered bootstrap of the paired difference and reported with its method; point-estimate differences in §5.5 are reported without difference-CIs and should be read alongside the overlapping cell CIs.

## 6. Reproducibility, provenance, and corrections log

**Software.** `ScalarTensor-Bench` v1.0.0 (GitHub release `v1.0.0`, commit `c34cdd5`; HEAD `eaed027` stamps the Zenodo DOI), MIT License, Python ≥3.12, dependencies `numpy>=1.26.0, scipy>=1.11.0, matplotlib>=3.8.0, pandas>=2.1.0`. Zenodo record 25403387 (DOI `10.5281/zenodo.25403387`, published 19 Dec 2026, Software, MIT) was verified live via the Zenodo API and DOI resolution on 30 December 2026. The v1.1.0 changes in this manuscript (disentangling, §2.3–2.4, §5.4–5.7) require a new repo tag (`v1.1.0`) and a new Zenodo version deposit before the DOI is cited for v1.1.0 content; until then cite v1.0.0 for code and this manuscript version for text. No `.npz` data file exists in the v1.0.0 repo (verified by full-tree and git-history listing); synthetic data are generated deterministically by `src/data_generator.py` (`seed = 42`), so there is nothing to move to release assets. If a future version adds cached arrays, they must be excluded via `.gitignore` and deposited as release assets, not committed.

**Verification.** `verify_key_cell.py` does not exist in the repo. The equivalent check — rerunning the three key cells with the repo's own protocol — was performed 30 December 2026 and reproduced `0.6842 / 0.7838 / 0.7668` exactly (§5.5). The Auditor Gate (`src/auditor_gate.py`, 8 gates) passes on an unmodified copy (independent re-audit 30 December 2026; gradcheck max relative error `2.785e-07`). Environment for the rerun: Linux sandbox, Python 3.x, NumPy/SciPy/matplotlib/pandas per `requirements.txt` (exact versions in `results/disentangle_rerun.json` provenance note / rerun log).

**Corrections vs v1.0.0 draft.** (1) Bundle disentangled; headline driver corrected to input scaling (§5.5). (2) Weight-decay qualifier added (§2.4, §5.4). (3) Spurious CI statement removed (§5.7). (4) Declarations added (§7). (5) References completed with DOIs (§8). (6) Table 3.1 to be reconciled by Auditor Gate at build; Figure 5 to be regenerated/captioned for bundle labels. The v1.0.0 draft file is unchanged in the v1.0.0 release.

**Prior venue.** A MediArXiv submission was rejected on 26 December 2026 for scope mismatch (no DOI was issued by that venue). This manuscript is therefore submitted as a new preprint to arXiv (`cs.LG` primary; `cs.CV` cross-list to be confirmed at submission) subject to endorsement. No version of this work has been previously published as a preprint with a DOI other than the Zenodo software deposit above.

## 7. Declarations

**Author:** Khaled Alazab, ORCID https://orcid.org/0009-0009-1978-7644. Affiliation as in header. **Funding:** No external funding was received for this work. **Conflicts of interest:** The author is the sole director and shareholder of BU2Full Ltd, a UK company. The company had no role in the design, data, analysis or manuscript of this work and stands to gain nothing from the results; the code is released under MIT. **AI-use disclosure:** AI coding/research assistants were used for code drafting, execution, and manuscript preparation support under the author's direction and verification (including independent reruns and Auditor Gate checks reported here). The author takes full responsibility for the content, numbers, and claims. **Data availability:** Synthetic data only, generated deterministically (`seed = 42`) by `src/data_generator.py`; no patient data were used. **Code availability:** https://github.com/KH3aled/ScalarTensor-Bench (MIT). **Ethics:** No human-subjects data; no ethics approval required. This is a synthetic proof-of-concept and is not a clinical device or clinical validation.

## 8. References

1. Braman N, Gordon JWH, Goossens ET, Willis C, Stumpe MC, Venkataraman J. Deep Orthogonal Fusion: Multimodal Prognostic Biomarker Discovery Integrating Radiology, Pathology, Genomic, and Clinical Data. *MICCAI* 2021. doi:10.1007/978-3-030-87240-3_64 (arXiv:2107.00648).
2. Chen RJ, Lu MY, Wang J, et al. Pathomic Fusion: An Integrated Framework for Fusing Histopathology and Genomic Features for Cancer Diagnosis and Prognosis. *IEEE Transactions on Medical Imaging* 2022;41(4):757–770. doi:10.1109/TMI.2020.3021387.
3. Daneshjou R, Vodrahalli K, Novoa RA, et al. Disparities in dermatology AI performance on a diverse, curated clinical image set. *Science Advances* 2022. doi:10.1126/sciadv.abq6147.
4. Groh M, Badri O, Daneshjou R, et al. Deep learning-aided decision support for diagnosis of skin disease across skin tones. *Nature Medicine* 2024. doi:10.1038/s41591-023-02728-3.
5. Martin AR, Kanai M, Kamatani Y, Okada Y, Neale BM, Daly MJ. Clinical use of current polygenic risk scores may exacerbate health disparities. *Nature Genetics* 2019. doi:10.1038/s41588-019-0379-x.
6. Wong CK, et al. Melanoma risk prediction based on a polygenic risk score and clinical risk factors. *Melanoma Research* 2023. doi:10.1097/CMR.0000000000000896. (68-SNP PRS; UK Biobank.) — Full author list and pagination to be confirmed from PubMed record PMID 37096571 before submission; do not cite as "Validation of a 68-SNP…" (v1.0.0 draft title was inaccurate).

## Figure captions (for LaTeX build)

- **Figure 1.** Gradient dominance curves across the `D_img` sweep (v1.0.0). Applied ratios; see §3.2 note on raw vs applied for `AttentionGatedMMO`.
- **Figure 2.** Asymmetry sweep: AUROC and equity gap vs `D_img/D_gen` (v1.0.0).
- **Figure 3.** Head-to-head model comparison at `D_img = 2048` with 95% CIs (v1.0.0).
- **Figure 4.** Equity subgroup audit by Fitzpatrick group (v1.0.0).
- **Figure 5.** Factorial ablation at `D_img = 2048` (v1.0.0 bundle labels). **Regenerate for v1.1.0** to show disentangling cells (§5.5) or retain with caption: "Bundle = input scaling + WD boost + gradient balancing (§2.3)."

---

*End of corrected manuscript text (v1.1.0). Companion files: verification rerun log, blocker board, upload checklist, DeepGraph map.*
