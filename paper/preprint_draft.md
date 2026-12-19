# Overcoming the Scalar-Tensor Barrier in Multimodal Dermatology AI: A Synthetic Proof-of-Concept Benchmark of Gradient Dominance, Multimodal Orthogonalisation, and Skin-Tone Equity

**Author:** Khaled Alazab (ORCID: `https://orcid.org/0009-0009-1978-7644`)  
**Study Type:** Synthetic Proof-of-Concept Computational Benchmark (Pre-Clinical Validation Blueprint)  
**Affiliation:** Independent Clinical AI Researcher (MSc Artificial Intelligence in Healthcare)  
**Artifact Repository:** `ScalarTensor_Bench` ([https://github.com/KH3aled/ScalarTensor-Bench](https://github.com/KH3aled/ScalarTensor-Bench), v1.0.0, MIT License; Zenodo DOI: `10.5281/zenodo.25403387`)  

## Abstract

**Background:** Precision oncology requires integrating germline genetic susceptibility with phenotypic imaging. Whereas chronic kidney disease AI routinely integrates tabular clinical markers with polygenic risk scores (PRS), dermatology remains siloed between image-only dermoscopy networks and tabular genetic models. We previously proposed the *Scalar-Tensor Barrier Hypothesis*: extreme dimensional asymmetry between visual embeddings (`D_img = 2048`) and validated melanoma germline vectors (`D_gen = 68` SNPs; `30.12:1` embedding asymmetry, `2,214:1` at raw pixel input) induces gradient dominance during naive end-to-end fusion, silencing germline information while amplifying skin-tone and ancestry disparities (*double-exclusion shift*).

**Methods (Synthetic Proof-of-Concept):** Because no public dermoscopy dataset currently links skin-lesion images with germline genotypes, we introduce `ScalarTensor_Bench`, a deterministic, controlled synthetic proof-of-concept benchmark (`seed = 42`, 640 patients, 1942 lesions across Fitzpatrick Skin Types `FST I-II`, `FST III-IV`, and `FST V-VI`) enforcing strict patient-level `GroupKFold` splits (0 patient overlaps across 75 splits). We sweep `D_img` across `64`, `512`, and `2048` dimensions paired with `68` germline SNPs and a European-derived scalar PRS across 5 seeds x 5 folds using an analytical-gradient NumPy engine verified against central finite differences (max relative error `6.965e-07`), comparing `ImageOnlyNet`, `TwoStageCascade` (score-level logistic fusion falsification control), `NaiveConcatFusion`, and `AttentionGatedMMO` (genomic sigmoid gating `z = sigmoid(W_g h_gen + b_g)`, Braman's Multimodal Orthogonalisation nuclear-norm loss, balanced gradient scaling, and training-fold subgroup weighting), followed by a 6-variant factorial ablation at `D_img = 2048`.

**Results:** Under naive concatenation, the image-to-genomic L2 gradient norm ratio escalates from `0.92` (`D_img = 64`) to `3.76` (`D_img = 512`) and `7.37` (`D_img = 2048`), driving permutation genomic ΔAUROC down to `0.0191` and leaving an `FST I-II` minus `FST V-VI` equity gap of `0.0973`. At `D_img = 2048`, `TwoStageCascade` reaches AUROC `0.7202` (95% CI `[0.6960, 0.7452]`, equity gap `0.1144`). Factorial ablation demonstrates that **balanced gradient scaling alone (`GradScale_Only`)** is the primary driver overcoming the Scalar-Tensor Barrier—achieving the highest overall AUROC `0.7838` (`+0.0636` over `TwoStageCascade` `0.7202`, `+0.0996` over `NaiveConcatFusion`), lowest Brier error `0.1870`, and near-zero equity gap `-0.0005`—whereas unscaled `AttentionGate_Only` (`0.7322`), `MMO_Only` (`0.6809`), and `AttentionGatedMMO_NoGradScale` (`0.7316`) remain bottlenecked by visual gradient dominance. Combining balanced gradient scaling with genomic sigmoid gating and Braman MMO (`AttentionGatedMMO_Full`) maintains balanced gradients (`1.00`), achieves overall AUROC `0.7668` (95% CI `[0.7388, 0.7915]`, Brier `0.1929`), maximizes explicit permutation genomic utilization (`0.1757`), surpasses `ImageOnlyNet` by `+0.1027`, `NaiveConcatFusion` by `+0.0826`, and `TwoStageCascade` by `+0.0466`, and constrains the `FST I-II` vs `FST V-VI` equity gap to `-0.0311` (`|ΔAUROC| = 0.0311 <= 0.05`).

**Conclusions:** As a controlled synthetic proof-of-concept, this benchmark demonstrates that dimensional asymmetry alone is sufficient to induce gradient dominance and functional unimodality in naive multimodal dermatology networks, establishing an auditable methodological blueprint (`src/isic_adapter.py`) ready for prospective linked clinical-genomic cohorts.

## 1. Introduction

Comparative review of AI architectures integrating genome-wide association study (GWAS) data across chronic kidney disease and dermatological malignancies revealed a striking *Maturity Gap*: nephrology possesses validated multi-ancestry polygenic-clinical architectures, whereas dermatology exhibits zero validated end-to-end architectures fusing germline polygenic data with dermoscopic neural networks—even at the contemporary foundation-model frontier. We hypothesized that this asymmetry is structural rather than incidental: when a high-dimensional visual tensor (`224 x 224 x 3 = 150,528` pixels; `2,048` penultimate embedding channels) is naively concatenated with a `68`-SNP germline risk vector, visual gradients dominate backpropagation, starving the genomic subnetwork while compounding European GWAS portability loss and darker-skin dermoscopic domain shift (*double-exclusion shift*). Here we present a **Synthetic Proof-of-Concept** benchmark isolating these exact optimization dynamics under strict zero-leakage auditing.

## 2. Methods

### 2.1 Synthetic Proof-of-Concept Cohort & Zero-Leakage Patient Splitting

To isolate dimensional asymmetry without confounding recruitment bias prior to prospective biobank linkage, we constructed a deterministic synthetic proof-of-concept multi-lesion clinical cohort (`seed = 42`, 640 unique patients, 1942 dermoscopic lesions, malignancy prevalence `0.4253`) stratified across `FST I-II` (1217 lesions), `FST III-IV` (481 lesions), and `FST V-VI` (244 lesions). Each patient carries a `68`-SNP germline vector comprising European-enriched pigmentation loci, trans-ancestry conserved DNA-repair loci with non-linear epistatic interactions, and background variants, alongside a European-derived scalar PRS exhibiting realistic portability attenuation in `FST V-VI`. Lesion visual embeddings are projected into `D_img` in `(64, 512, 2048)` with melanin-contrast attenuation and elevated visual noise in `FST V-VI`. All evaluations enforce strict patient-level `GroupKFold` (`5` folds x `5` seeds; `0` overlapping patients across `75` splits) with fold-local feature standardization.

### 2.2 Architectures, Factorial Ablation, and Analytical Backpropagation Verification

1. **`ImageOnlyNet`**: Unimodal SiLU vision MLP baseline.
2. **`TwoStageCascade` (Section 5.4.3 Falsification Control)**: Internal patient-grouped out-of-fold image logits combined with scalar PRS via pure-NumPy L2-regularized logistic regression.
3. **`NaiveConcatFusion`**: Direct end-to-end concatenation `[h_img, h_gen]` trained with standard momentum SGD.
4. **`AttentionGatedMMO`**: Projects dimension-scaled visual features `h_img` and genomic features `h_gen`, applies a genomic sigmoid gate `z = sigmoid(W_g h_gen + b_g)` yielding `h_gated = z ⊙ h_img`, regularizes cross-modal redundancy via Braman's smooth nuclear-norm Multimodal Orthogonalisation loss `L_MMO = (||H_img||_* + ||H_gen||_* - ||[H_img, H_gen]||_*) / B`, applies geometric-mean balanced gradient scaling between visual and genomic branches, and uses inverse-subgroup-frequency weights computed strictly within each training fold.

All neural layers, SVD nuclear-norm gradients, tie-aware Mann-Whitney U AUROC, Brier calibration, and IRLS logistic regression are implemented analytically in float64 NumPy (zero `sklearn` or `torch` dependencies) and verified via central finite differences (`eps = 1e-6`, max relative error `6.965e-07 < 1e-5`). To disentangle the individual contributions of gating, MMO loss, and balanced gradient scaling, we further execute a 6-variant factorial ablation at `D_img = 2048`.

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

### 3.2 Gradient Dominance and Genomic Starvation

Across the dimensionality sweep, `NaiveConcatFusion` displays monotonic gradient dominance: `||∇_img||_2 / ||∇_gen||_2` rises from `0.92` (`D_img = 64`) to `3.76` (`D_img = 512`) and `7.37` (`D_img = 2048`). Concurrently, its permutation genomic ΔAUROC declines from `0.1432` to `0.0191`, confirming functional collapse toward a unimodal classifier (`NaiveConcatFusion` minus `ImageOnlyNet` = `0.0201` at `D_img = 2048`). `AttentionGatedMMO` holds the applied gradient norm ratio near unity (`1.00`, `1.00`, and `1.00`) while preserving robust genomic contribution (`0.1757` at `D_img = 2048`). See `figures/fig1_gradient_dominance_curves.png` and `figures/fig2_asymmetry_sweep.png`.

### 3.3 Falsification Control and Equity Audit

At `D_img = 2048`, `TwoStageCascade` improves over `ImageOnlyNet` (`0.7202` vs `0.6641`), validating that decoupled score-level PRS fusion avoids gradient starvation. However, because it relies solely on a Euro-derived scalar PRS without cross-modal feature modulation, `AttentionGatedMMO` (`0.7668`, Brier `0.1929`) exceeds `TwoStageCascade` by `+0.0466` AUROC overall and elevates `FST V-VI` AUROC from `0.5834` (`ImageOnlyNet`) and `0.6244` (`TwoStageCascade`) to `0.7788`, closing the `FST I-II` minus `FST V-VI` equity gap to `-0.0311` (`|gap| = 0.0311 <= 0.05`). See `figures/fig3_model_comparison_ci.png` and `figures/fig4_equity_subgroup_audit.png`.

**Methodological Note on Mild `FST V-VI` Advantage Under `AttentionGatedMMO`:** In this synthetic proof-of-concept cohort, `AttentionGatedMMO` attains slightly higher AUROC on `FST V-VI` (`0.7788`) than on `FST I-II` (`0.7477`, signed gap `-0.0311`) because conserved trans-ancestry germline susceptibility pathways carry higher relative biological weight where melanin attenuates pigment-dependent visual cues. Once balanced gradient scaling eliminates visual gradient starvation and training-fold inverse-subgroup weighting protects minority-subgroup updates, `AttentionGatedMMO` fully exploits these conserved 68-SNP pathways whereas unimodal and Euro-PRS baselines cannot. Accordingly, this mild negative gap reflects the calibrated synthetic data-generating process and subgroup reweighting rather than a general claim that darker-skin clinical cohorts will automatically outperform lighter-skin cohorts prior to prospective external validation.

### 3.4 Factorial Ablation at Clinical Embedding Scale (`D_img = 2048`)

| Variant | Gate | MMO | GradScale | AUROC | 95% CI | Brier | Perm Genomic ΔAUROC | Grad Ratio | FST I-II | FST III-IV | FST V-VI | Equity Gap | Gap ≤ 0.05 |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| NaiveConcatFusion | OFF | OFF | OFF | 0.6842 | [0.6588, 0.7087] | 0.2622 | 0.0191 | 7.37 | 0.6997 | 0.6760 | 0.6024 | 0.0973 | FAIL |
| AttentionGate_Only | ON | OFF | OFF | 0.7322 | [0.7092, 0.7563] | 0.2223 | 0.0666 | 3.75 | 0.7402 | 0.7431 | 0.6714 | 0.0688 | FAIL |
| MMO_Only | OFF | ON | OFF | 0.6809 | [0.6478, 0.7105] | 0.2609 | 0.0202 | 6.41 | 0.6977 | 0.6739 | 0.6059 | 0.0918 | FAIL |
| GradScale_Only | OFF | OFF | ON | 0.7838 | [0.7603, 0.8064] | 0.1870 | 0.1605 | 1.00 | 0.7716 | 0.8143 | 0.7721 | -0.0005 | PASS |
| AttentionGatedMMO_NoGradScale | ON | ON | OFF | 0.7316 | [0.7083, 0.7565] | 0.2223 | 0.0657 | 3.77 | 0.7402 | 0.7422 | 0.6695 | 0.0707 | FAIL |
| AttentionGatedMMO_Full | ON | ON | ON | 0.7668 | [0.7388, 0.7915] | 0.1929 | 0.1757 | 1.00 | 0.7477 | 0.8018 | 0.7788 | -0.0311 | PASS |

Factorial ablation (Figure 5, `figures/fig5_factorial_ablation.png`) reveals a striking mechanistic hierarchy at `D_img = 2048`: without balanced gradient scaling, `MMO_Only` (AUROC `0.6809`, GradRatio `6.41`), `AttentionGate_Only` (AUROC `0.7322`, GradRatio `3.75`), and `AttentionGatedMMO_NoGradScale` (AUROC `0.7316`, GradRatio `3.77`) all remain partially or severely bottlenecked by visual gradient dominance and fail the `<= 0.05` equity threshold. Crucially, enabling balanced gradient scaling alone (`GradScale_Only`) restores unity gradient ratio (`1.00`), lifts AUROC to `0.7838` (`+0.0636` over `TwoStageCascade` `0.7202` and `+0.0996` over `NaiveConcatFusion`), attains the lowest Brier error (`0.1870`), and achieves near-perfect skin-tone parity (`-0.0005`). Adding genomic sigmoid gating and Braman MMO (`AttentionGatedMMO_Full`, AUROC `0.7668`, Brier `0.1929`, delta vs `GradScale_Only` = `-0.0170`) further increases explicit permutation genomic utilization (`0.1757` vs `0.1605`) while maintaining equity compliance (`-0.0311`), demonstrating that optimization-level gradient balancing—rather than attention gating or MMO alone—is the primary driver overcoming the Scalar-Tensor Barrier.

## 4. Discussion, Limitations & Clinical Translation Path

This study provides controlled **Synthetic Proof-of-Concept** empirical evidence for the Scalar-Tensor Barrier Hypothesis under strict patient-grouped cross-validation and an independent cryptographic Auditor Gate (`results/AUDIT_RECEIPT.json`). Its primary limitation is the use of a calibrated synthetic cohort—necessary today because no open dermoscopy archive (ISIC, HAM10000, DDI) releases paired germline SNP genotypes alongside clinical images. To enable immediate external validation once institutional or UK Biobank-linked cohorts become available, `src/isic_adapter.py` provides a schema-validated drop-in adapter preserving identical training, calibration, and equity-audit protocols.

## References

1. Braman N, Gordon JWH, Goossens ET, Willis C, Stumpe MC, Venkataraman J. Deep Orthogonal Fusion: Multimodal Prognostic Biomarker Discovery Integrating Radiology, Pathology, Genomic, and Clinical Data. *MICCAI* 2021.
2. Chen RJ, Lu MY, Wang J, et al. Pathomic Fusion: An Integrated Framework for Fusing Histopathology and Genomic Features for Cancer Diagnosis and Prognosis. *IEEE TMI* 2022.
3. Daneshjou R, Vodrahalli K, Novoa RA, et al. Disparities in dermatology AI performance on a diverse, curated clinical image set. *Science Advances* 2022.
4. Groh M, Badri O, Daneshjou R, et al. Deep learning-aided decision support for diagnosis of skin disease across skin tones. *Nature Medicine* 2024.
5. Martin AR, Kanai M, Kamatani Y, Okada Y, Neale BM, Daly MJ. Clinical use of current polygenic risk scores may exacerbate health disparities. *Nature Genetics* 2019.
6. Wong C, et al. Validation of a 68-SNP melanoma polygenic risk score with clinical risk factors. 2023.
