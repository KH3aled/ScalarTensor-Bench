"""Deterministic multimodal clinical benchmark generator for the Scalar-Tensor Barrier.

Simulates a multi-lesion dermatology + germline genomics cohort (seed=42) with:
- Image embeddings across dimensional sweep D_img in {64, 512, 2048}
- D_gen = 68 germline SNPs (reflecting Wong et al., 2023 melanoma polygenic architecture)
  paired with a scalar European-derived Polygenic Risk Score (PRS)
- Multiple dermoscopic lesions per patient_id with strict GroupKFold patient-level splits
  guaranteeing zero patient leakage between train and test folds
- Stratified Fitzpatrick Skin Type / ancestry subgroups (FST I-II, FST III-IV, FST V-VI)
  simulating double-exclusion shift (Euro-biased GWAS PRS attenuation + darker-skin
  dermoscopic visual domain shift)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

D_IMG_SWEEP: tuple[int, ...] = (64, 512, 2048)
D_GEN_SNPS: int = 68
SUBGROUPS: tuple[str, ...] = ("FST I-II", "FST III-IV", "FST V-VI")
SUBGROUP_PROBS: tuple[float, ...] = (0.64, 0.22, 0.14)


@dataclass
class MultimodalClinicalCohort:
    """Container for one deterministic D_img benchmark cohort."""

    d_img: int
    d_gen: int
    seed: int
    n_patients: int
    n_lesions: int
    X_img: np.ndarray            # (N, D_img) float64
    X_gen: np.ndarray            # (N, 68) float64 standardized SNP dosages
    prs: np.ndarray              # (N, 1) float64 scalar European-derived PRS
    y: np.ndarray                # (N,) int64 binary malignancy label (0/1)
    patient_ids: np.ndarray      # (N,) int64 patient identifier
    lesion_ids: np.ndarray       # (N,) str unique lesion identifier
    subgroups: np.ndarray        # (N,) str in {"FST I-II", "FST III-IV", "FST V-VI"}
    metadata: pd.DataFrame

    @property
    def asymmetry_ratio(self) -> float:
        return float(self.d_img) / float(self.d_gen)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def generate_clinical_cohort(
    d_img: int = 2048,
    n_patients: int = 640,
    d_gen: int = D_GEN_SNPS,
    seed: int = 42,
    min_lesions: int = 2,
    max_lesions: int = 4,
) -> MultimodalClinicalCohort:
    """Generate a deterministic multi-lesion clinical cohort for a given D_img.

    Crucially, patient-level genetics, subgroup assignments, latent lesion morphology,
    and true malignancy outcomes are generated from a shared base RNG stream (seed)
    independent of D_img, while the ambient image embedding projection depends on D_img.
    This isolates the dimensional asymmetry (D_img / D_gen) as the controlled variable.
    """
    if d_img < 16:
        raise ValueError(f"d_img must be >= 16, got {d_img}")
    if d_gen != D_GEN_SNPS:
        raise ValueError(f"d_gen must be {D_GEN_SNPS} for benchmark comparability, got {d_gen}")

    rng_base = np.random.default_rng(seed)
    rng_proj = np.random.default_rng(seed + 10_000 + d_img)

    # 1. Patient-level subgroup assignments (simulating clinical + GWAS representation skew)
    patient_subgroup_idx = rng_base.choice(len(SUBGROUPS), size=n_patients, p=SUBGROUP_PROBS)
    patient_subgroups = np.array([SUBGROUPS[i] for i in patient_subgroup_idx], dtype=object)

    # 2. Patient-level 68-SNP germline profiles with realistic ancestry allele-frequency shifts
    #    SNPs 0..19: European-enriched pigmentation/MC1R-like risk alleles (strong in Euro PRS)
    #    SNPs 20..39: Trans-ancestry conserved DNA-repair / cell-cycle alleles (equitable signal)
    #    SNPs 40..67: Background polygenic / low-effect / LD-correlated variants
    base_maf = rng_base.uniform(0.08, 0.45, size=d_gen)
    patient_snps = np.zeros((n_patients, d_gen), dtype=np.float64)

    for idx_sub in range(len(SUBGROUPS)):
        mask = patient_subgroup_idx == idx_sub
        n_sub = int(mask.sum())
        if n_sub == 0:
            continue
        maf = base_maf.copy()
        if idx_sub == 1:  # FST III-IV moderate LD/AF shift
            maf[:20] = np.clip(maf[:20] * 0.72 + 0.04, 0.03, 0.48)
        elif idx_sub == 2:  # FST V-VI stronger Euro-GWAS LD/AF attenuation on Euro-only SNPs
            maf[:20] = np.clip(maf[:20] * 0.42 + 0.03, 0.02, 0.48)
        patient_snps[mask] = rng_base.binomial(2, maf, size=(n_sub, d_gen)).astype(np.float64)

    # Standardize SNP matrix globally (zero mean, unit std; training-fold re-standardization
    # is also applied inside the experiment runner to ensure zero distributional leakage)
    snp_mean = patient_snps.mean(axis=0, keepdims=True)
    snp_std = patient_snps.std(axis=0, keepdims=True) + 1e-8
    patient_snps_std = (patient_snps - snp_mean) / snp_std

    # True germline effect weights
    w_euro_snps = rng_base.normal(0.0, 0.35, size=20)
    w_shared_snps = rng_base.normal(0.0, 0.45, size=20)
    w_bg_snps = rng_base.normal(0.0, 0.04, size=d_gen - 40)

    # Scalar European-trained PRS (heavily relies on Euro-discovered loci 0..19, weak weight on 20..39)
    prs_weights = np.concatenate([w_euro_snps * 1.15, w_shared_snps * 0.25, w_bg_snps])
    patient_prs_raw = patient_snps_std @ prs_weights + rng_base.normal(0.0, 0.35, size=n_patients)
    # Simulate reduced LD tagging of Euro PRS in FST V-VI (Martin et al., 2019 portability gap)
    prs_portability = np.where(patient_subgroup_idx == 2, 0.48, np.where(patient_subgroup_idx == 1, 0.78, 1.0))
    patient_prs = patient_prs_raw * prs_portability + rng_base.normal(0.0, 0.35, size=n_patients) * (1.0 - prs_portability)
    patient_prs = (patient_prs - patient_prs.mean()) / (patient_prs.std() + 1e-8)

    # True biological germline susceptibility (Euro + conserved trans-ancestry + epistatic pathway)
    g_euro = patient_snps_std[:, :20] @ w_euro_snps
    g_shared = patient_snps_std[:, 20:40] @ w_shared_snps
    # Conserved epistatic pathway signal (non-linear interaction across DNA-repair loci)
    g_epistatic = 0.65 * np.tanh(patient_snps_std[:, 20:26].sum(axis=1) / 2.2) * np.tanh(
        patient_snps_std[:, 26:32].sum(axis=1) / 2.2
    )
    # Standardize components
    g_euro = (g_euro - g_euro.mean()) / (g_euro.std() + 1e-8)
    g_shared = (g_shared - g_shared.mean()) / (g_shared.std() + 1e-8)
    g_epistatic = (g_epistatic - g_epistatic.mean()) / (g_epistatic.std() + 1e-8)

    # Patient-level germline biological risk (conserved trans-ancestry pathways have strong
    # biological penetrance across all ancestries; Euro-specific loci attenuate in FST V-VI)
    shared_weight = np.where(patient_subgroup_idx == 2, 1.35, np.where(patient_subgroup_idx == 1, 1.05, 0.90))
    patient_gen_risk = 0.45 * g_euro * prs_portability + shared_weight * g_shared + 0.55 * g_epistatic
    patient_gen_risk = (patient_gen_risk - patient_gen_risk.mean()) / (patient_gen_risk.std() + 1e-8)

    # Patient-level germline modulation factor (controls how visual atypia translates to malignancy)
    patient_gate_signal = np.tanh(0.95 * g_shared + 0.60 * g_epistatic + 0.25 * g_euro)

    # 3. Expand to multiple lesions per patient (strict patient clustering)
    lesion_counts = rng_base.integers(min_lesions, max_lesions + 1, size=n_patients)
    n_lesions = int(lesion_counts.sum())

    k_latent = 8  # True dermoscopic morphological latent factors
    patient_ids = np.repeat(np.arange(n_patients, dtype=np.int64), lesion_counts)
    subgroups = np.repeat(patient_subgroups, lesion_counts)
    subgroup_idx = np.repeat(patient_subgroup_idx, lesion_counts)

    lesion_ids_list: list[str] = []
    for pid, cnt in enumerate(lesion_counts):
        for j in range(int(cnt)):
            lesion_ids_list.append(f"PAT{pid:04d}_LES{j+1:02d}")
    lesion_ids = np.array(lesion_ids_list, dtype=object)

    # Latent morphological factors per lesion (patient baseline + lesion-specific variation)
    patient_skin_baseline = rng_base.normal(0.0, 0.35, size=(n_patients, k_latent))
    Z_morph = patient_skin_baseline[patient_ids] + rng_base.normal(0.0, 0.93, size=(n_lesions, k_latent))

    # Subgroup-dependent visual signal attenuation (simulating ISIC/DDI domain shift on FST V-VI)
    # Factors 0..3: pigmentation-sensitive dermoscopic cues (attenuated in FST V-VI)
    # Factors 4..7: structural/vascular/border cues (more conserved, gated by germline context)
    w_morph_pigment = np.array([0.85, -0.70, 0.60, -0.55])
    w_morph_struct = np.array([0.55, -0.50, 0.45, 0.40])

    vis_pigment_signal = Z_morph[:, :4] @ w_morph_pigment
    vis_struct_signal = Z_morph[:, 4:] @ w_morph_struct
    vis_pigment_signal = (vis_pigment_signal - vis_pigment_signal.mean()) / (vis_pigment_signal.std() + 1e-8)
    vis_struct_signal = (vis_struct_signal - vis_struct_signal.mean()) / (vis_struct_signal.std() + 1e-8)

    # True clinical malignancy log-odds:
    # - Main visual effect (stronger on FST I-II; attenuated visual signal on FST V-VI)
    # - Main germline effect (conserved across subgroups; higher relative importance in FST V-VI)
    # - Cross-modal multiplicative interaction (germline pathway modulates structural visual atypia)
    gen_risk_lesion = patient_gen_risk[patient_ids]
    gate_lesion = patient_gate_signal[patient_ids]

    # Visual reliability on pigment cues drops in FST V-VI (double-exclusion domain shift),
    # while conserved germline + melanin-independent structural visual cues preserve true
    # multimodal predictability when properly gated.
    vis_reliability = np.where(subgroup_idx == 2, 0.40, np.where(subgroup_idx == 1, 0.80, 1.0))
    gen_boost = np.where(subgroup_idx == 2, 1.45, np.where(subgroup_idx == 1, 1.15, 1.0))
    # Cross-modal interaction: borderline structural atypia modulated by germline susceptibility
    cross_modal_term = 0.95 * gate_lesion * vis_struct_signal + 0.45 * (gate_lesion * np.abs(vis_pigment_signal))

    logits = (
        -0.45
        + 1.35 * vis_reliability * vis_pigment_signal
        + 0.75 * vis_struct_signal
        + 1.25 * gen_boost * gen_risk_lesion
        + cross_modal_term
        + rng_base.normal(0.0, 0.45, size=n_lesions)
    )
    probs = _sigmoid(logits)
    y = (rng_base.uniform(0.0, 1.0, size=n_lesions) < probs).astype(np.int64)

    # 4. Project latent morphology into ambient D_img-dimensional embedding space
    #    Simulates CNN/ViT penultimate embeddings: low-rank informative subspace +
    #    high-dimensional dermoscopic background nuisance + subgroup melanin shift.
    Q_raw = rng_proj.normal(0.0, 1.0, size=(k_latent, d_img))
    # Orthonormalize rows so total latent signal norm is invariant across D_img
    Q_signal, _ = np.linalg.qr(Q_raw.T)
    P_signal = Q_signal[:, :k_latent].T  # (k_latent, d_img), orthonormal rows

    # Construct observed visual latent factors with FST V-VI imaging noise & contrast attenuation
    Z_obs = Z_morph.copy()
    fst56_mask = subgroup_idx == 2
    fst34_mask = subgroup_idx == 1
    # Melanin-contrast attenuation on pigment channels in FST V-VI; structural channels remain informative
    Z_obs[fst56_mask, :4] = 0.38 * Z_obs[fst56_mask, :4] + rng_proj.normal(0.0, 1.10, size=(int(fst56_mask.sum()), 4))
    Z_obs[fst56_mask, 4:] = 0.90 * Z_obs[fst56_mask, 4:] + rng_proj.normal(0.0, 0.35, size=(int(fst56_mask.sum()), 4))
    Z_obs[fst34_mask, :4] = 0.80 * Z_obs[fst34_mask, :4] + rng_proj.normal(0.0, 0.40, size=(int(fst34_mask.sum()), 4))

    # Ambient nuisance noise (scale ~1.0 per dim -> total L2 norm grows as sqrt(D_img),
    # replicating real ResNet-50 / ViT penultimate tensor scaling!)
    signal_scale = np.sqrt(d_img / float(k_latent)) * 0.65
    X_img = (Z_obs @ P_signal) * signal_scale

    # Add subgroup appearance shift vector (skin-tone background shift in CNN feature space)
    tone_shift_vec = rng_proj.normal(0.0, 0.45, size=(1, d_img))
    X_img[fst34_mask] += 0.55 * tone_shift_vec
    X_img[fst56_mask] += 1.35 * tone_shift_vec

    # Add realistic correlated background nuisance dimensions (dermoscopy artifacts, hair, ruler, illumination)
    n_nuisance_factors = 16
    U_nuis = rng_proj.normal(0.0, 1.0, size=(n_lesions, n_nuisance_factors))
    V_nuis = rng_proj.normal(0.0, 1.0 / np.sqrt(n_nuisance_factors), size=(n_nuisance_factors, d_img))
    X_img += 0.65 * (U_nuis @ V_nuis) + rng_proj.normal(0.0, 0.75, size=(n_lesions, d_img))

    X_gen = patient_snps_std[patient_ids].astype(np.float64)
    prs_col = patient_prs[patient_ids].reshape(-1, 1).astype(np.float64)

    metadata = pd.DataFrame(
        {
            "lesion_id": lesion_ids,
            "patient_id": patient_ids,
            "subgroup": subgroups,
            "y_malignant": y,
            "prs": prs_col[:, 0],
        }
    )

    return MultimodalClinicalCohort(
        d_img=d_img,
        d_gen=d_gen,
        seed=seed,
        n_patients=n_patients,
        n_lesions=n_lesions,
        X_img=X_img.astype(np.float64),
        X_gen=X_gen,
        prs=prs_col,
        y=y,
        patient_ids=patient_ids,
        lesion_ids=lesion_ids,
        subgroups=subgroups,
        metadata=metadata,
    )


def build_patient_grouped_folds(
    patient_ids: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create deterministic patient-level GroupKFold splits in pure NumPy (zero sklearn DLLs).

    Assigns unique patients (shuffled deterministically per seed, ordered by descending
    lesion count within tie-broken permutation) greedily to the fold with the fewest
    lesions so folds remain size-balanced with strictly zero patient_id overlap.
    """
    unique_patients = np.unique(patient_ids)
    rng = np.random.default_rng(seed)
    permuted_patients = rng.permutation(unique_patients)

    # Pre-index lesion positions per patient
    pid_to_indices: dict[int, np.ndarray] = {}
    for idx, pid in enumerate(patient_ids):
        pid_int = int(pid)
        pid_to_indices.setdefault(pid_int, []).append(idx)

    # Greedy balanced assignment of whole patients to folds (matches GroupKFold balancing)
    fold_patient_lists: list[list[int]] = [[] for _ in range(n_splits)]
    fold_lesion_counts = [0 for _ in range(n_splits)]
    # Sort descending by lesion count while preserving per-seed permutation order for ties
    ordered_patients = sorted(
        (int(p) for p in permuted_patients),
        key=lambda p: len(pid_to_indices[p]),
        reverse=True,
    )
    for pid in ordered_patients:
        smallest_fold = min(range(n_splits), key=lambda f: fold_lesion_counts[f])
        fold_patient_lists[smallest_fold].append(pid)
        fold_lesion_counts[smallest_fold] += len(pid_to_indices[pid])

    all_indices = np.arange(len(y), dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f_idx in range(n_splits):
        te_list: list[int] = []
        for pid in fold_patient_lists[f_idx]:
            te_list.extend(pid_to_indices[pid])
        test_idx = np.sort(np.array(te_list, dtype=np.int64))
        test_mask = np.zeros(len(y), dtype=bool)
        test_mask[test_idx] = True
        train_idx = all_indices[~test_mask]

        # Hard invariant: zero patient overlap
        train_patients = set(patient_ids[train_idx].tolist())
        test_patients = set(patient_ids[test_idx].tolist())
        overlap = train_patients.intersection(test_patients)
        if overlap:
            raise RuntimeError(f"Patient leakage detected: {len(overlap)} overlapping patient_ids!")
        folds.append((train_idx, test_idx))
    return folds


def verify_zero_patient_leakage(
    patient_ids: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Audit utility confirming zero patient_id overlap across all train/test folds."""
    fold_reports = []
    total_overlaps = 0
    for fold_idx, (tr, te) in enumerate(folds):
        tr_p = set(patient_ids[tr].tolist())
        te_p = set(patient_ids[te].tolist())
        ov = tr_p.intersection(te_p)
        total_overlaps += len(ov)
        fold_reports.append(
            {
                "fold": fold_idx,
                "n_train_lesions": int(len(tr)),
                "n_test_lesions": int(len(te)),
                "n_train_patients": int(len(tr_p)),
                "n_test_patients": int(len(te_p)),
                "patient_overlap": int(len(ov)),
            }
        )
    return {
        "zero_patient_leakage": total_overlaps == 0,
        "total_overlaps": int(total_overlaps),
        "n_folds": len(folds),
        "folds": fold_reports,
    }


if __name__ == "__main__":
    cohort = generate_clinical_cohort(d_img=2048, seed=42)
    folds = build_patient_grouped_folds(cohort.patient_ids, cohort.y, n_splits=5, seed=42)
    audit = verify_zero_patient_leakage(cohort.patient_ids, folds)
    print(
        f"Cohort ready: N_lesions={cohort.n_lesions}, N_patients={cohort.n_patients}, "
        f"D_img={cohort.d_img}, D_gen={cohort.d_gen} (ratio={cohort.asymmetry_ratio:.2f}:1), "
        f"prevalence={cohort.y.mean():.3f}"
    )
    print("Subgroup counts:", cohort.metadata["subgroup"].value_counts().to_dict())
    print("Leakage audit:", audit["zero_patient_leakage"])
