# Corrective ablation: protocol fixed before any corrective run

Written after reading the v1.0.0 code and published results (commit eaed027), and before running any cell below.
This is a time-stamped internal protocol, not a public pre-registration.

## Question
Is geometric-mean gradient balancing (B) the primary driver of the AUROC gain that v1.0.0 attributes to "GradScale_Only"?

## Factors bundled in v1.0.0 "GradScale_Only" versus "NaiveConcatFusion"
- B gradient balancing (models.py:958-965)
- S image input scaling by 1/sqrt(D_img/D_gen) (models.py:805)
- D image weight decay multiplied by sqrt(D_img/D_gen) (models.py:806)
- W inverse-subgroup sample weights (ablation_study.py:289 versus 238)
- R training recipe: lr .016/.014, wd .012/.018, epochs 40/30 (ablation_study.py:283-285 versus 232-234)
- H genomic hidden width 32/24 (ablation_study.py:279 versus 231)

## Fixed backbone
Concatenation MLP, SiLU, 32 image + 32 genomic hidden units, momentum .9, batch 128, float64.
Recipe R0: lr .014, wd .018, 35 epochs. Recipe R1: lr .016, wd .012, 40 epochs (sensitivity only).
All cells share splits, initialisation seed and mini-batch order.

## Stages
A. Published cohort (seed 42), D=2048, 5 split seeds x 5 folds. 2^4 factorial B x S x D x W under R0 and R1,
   plus Gate, Gate+B, MMO, MMO+B, Gate+MMO+W, Gate+MMO+W+B under R0. Controls: image-only MLP, genomics-only
   L2 logistic regression on the 68 SNPs, genomics-only MLP, late fusion of image and SNP out-of-fold logits.
B. PRIMARY. 20 new cohorts (generator seeds 1001-1020), one 5-fold split each, D=2048, R0. Same cells and controls.
   The cohort is the unit of replication; paired differences, mean and 95% t-interval, n = 20.
C. Dimension versus input norm. Same 20 cohorts, D in {64, 512, 2048}: naive, B, S. Extra cell at D=64 with image
   inputs multiplied by sqrt(2048/64), which gives D=64 the input norm of D=2048.
D. Tuning control. lr in {.0035,.007,.014,.028} x wd in {.018,.06,.18}, 35 epochs, for naive, B, S. Select on
   cohorts 1001-1010 by mean AUROC, report on cohorts 1011-1020 only.

## Metrics
Out-of-fold pooled AUROC (primary); Brier; AUROC gap FST I-II minus V-VI; subgroup Brier and calibration-in-the-large;
sensitivity by subgroup at the global threshold giving 80% specificity; permutation drop for genotype (patients'
genotype vectors permuted between patients) and for image embeddings (rows permuted), 5 repeats.

## Decision rule (stage B, AUROC)
"Gradient balancing is the primary driver" is SUPPORTED only if all hold:
 1. (Naive+B) - Naive has a 95% CI above 0 and a mean of at least half of (Naive+B+S+D+W) - Naive.
 2. The factorial main effect of B exceeds that of each of S, D, W (paired 95% CI of each difference above 0).
 3. Removing B from the B+S+D+W bundle costs more AUROC than removing any other single factor (paired 95% CI above 0).
REFUTED if removing B from the bundle costs less than .01 AUROC (upper 95% limit below .01), or if another factor has
 a larger main effect (paired 95% CI excluding 0).
Otherwise INCONCLUSIVE: B contributes but is not shown to be primary.

"Fusion recovers a multimodal benefit" is supported only if the fused model beats genomics-only logistic regression
 (paired 95% CI above 0).

## What the paper must say
Supported: gradient balancing is the main driver in this simulator. Refuted: the v1.0.0 causal claim is withdrawn and
the factor that carries the gain is named. Inconclusive: the bundle helps, attribution is unresolved.
