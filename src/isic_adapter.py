"""Clean adapter interface for real dermoscopy + germline cohorts (ISIC / HAM10000 / DDI).

Allows dropping pre-extracted penultimate visual embeddings (e.g., ResNet-50 2048-d,
ConvNeXt, PanDerm, or MedGemma image embeddings) alongside paired clinical/genomic
tables (68-SNP dosage matrices or UK Biobank / melanoma PRS) directly into the
ScalarTensor_Bench pipeline without changing model or audit code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from data_generator import D_GEN_SNPS, MultimodalClinicalCohort

SupportedDatasetName = Literal["ISIC", "HAM10000", "DDI", "CUSTOM"]


class RealDermoscopyAdapter:
    """Drop-in loader mapping real ISIC / HAM10000 / DDI embeddings into MultimodalClinicalCohort.

    Expected disk layout when real data are supplied:
      - embeddings_path: `.npy` array of shape `(N, D_img)` aligned row-for-row with `metadata_csv`
      - metadata_csv: CSV containing columns:
          `lesion_id`, `patient_id`, `y_malignant` (0/1), `fitzpatrick_group`
          (mapped to `FST I-II`, `FST III-IV`, `FST V-VI`)
      - genomics_path (optional): `.npy` or `.csv` with `D_gen=68` SNP dosages + `prs` column.
        When germline genotypes are unavailable (e.g., public image-only ISIC/DDI releases),
        users can set `allow_synthetic_genomics_bridge=True` ONLY for architectural stress-testing
        (explicitly tagged in provenance metadata).
    """

    FST_CANONICAL_MAP: dict[str, str] = {
        "1": "FST I-II",
        "2": "FST I-II",
        "I": "FST I-II",
        "II": "FST I-II",
        "12": "FST I-II",
        "FST I-II": "FST I-II",
        "3": "FST III-IV",
        "4": "FST III-IV",
        "III": "FST III-IV",
        "IV": "FST III-IV",
        "34": "FST III-IV",
        "FST III-IV": "FST III-IV",
        "5": "FST V-VI",
        "6": "FST V-VI",
        "V": "FST V-VI",
        "VI": "FST V-VI",
        "56": "FST V-VI",
        "FST V-VI": "FST V-VI",
    }

    def __init__(self, dataset_name: SupportedDatasetName = "ISIC") -> None:
        self.dataset_name = dataset_name

    @classmethod
    def normalize_fitzpatrick(cls, raw_value: object) -> str:
        key = str(raw_value).strip()
        if key in cls.FST_CANONICAL_MAP:
            return cls.FST_CANONICAL_MAP[key]
        raise ValueError(
            f"Unrecognized Fitzpatrick value '{raw_value}'. Expected one of {sorted(cls.FST_CANONICAL_MAP)}"
        )

    def load_from_files(
        self,
        embeddings_path: Path | str,
        metadata_csv: Path | str,
        genomics_npy: Path | str | None = None,
        prs_column: str = "prs",
        seed: int = 42,
    ) -> MultimodalClinicalCohort:
        """Load real pre-extracted dermoscopy embeddings + paired germline SNP dosages."""
        emb_path = Path(embeddings_path)
        meta_path = Path(metadata_csv)
        if not emb_path.exists():
            raise FileNotFoundError(
                f"[{self.dataset_name}] Embeddings file not found: {emb_path}. "
                "Export penultimate CNN/ViT features as float64 .npy with shape (N, D_img)."
            )
        if not meta_path.exists():
            raise FileNotFoundError(f"[{self.dataset_name}] Metadata CSV not found: {meta_path}")

        X_img = np.load(emb_path).astype(np.float64)
        meta = pd.read_csv(meta_path)
        required_cols = {"lesion_id", "patient_id", "y_malignant", "fitzpatrick_group"}
        missing = required_cols - set(meta.columns)
        if missing:
            raise ValueError(f"[{self.dataset_name}] Missing required metadata columns: {sorted(missing)}")
        if len(meta) != X_img.shape[0]:
            raise ValueError(
                f"[{self.dataset_name}] Row mismatch: embeddings={X_img.shape[0]} vs metadata={len(meta)}"
            )

        if genomics_npy is None:
            raise FileNotFoundError(
                f"[{self.dataset_name}] Paired germline genomics matrix (.npy, shape N x {D_GEN_SNPS}) "
                "is required for multimodal evaluation. Public ISIC/HAM10000/DDI releases do not include "
                "germline DNA; supply institutional or UK Biobank-linked genotypes here."
            )
        gen_path = Path(genomics_npy)
        if not gen_path.exists():
            raise FileNotFoundError(f"[{self.dataset_name}] Genomics matrix not found: {gen_path}")

        X_gen = np.load(gen_path).astype(np.float64)
        if X_gen.shape != (len(meta), D_GEN_SNPS):
            raise ValueError(
                f"[{self.dataset_name}] Expected genomics shape {(len(meta), D_GEN_SNPS)}, got {X_gen.shape}"
            )

        if prs_column in meta.columns:
            prs = meta[prs_column].to_numpy(dtype=np.float64).reshape(-1, 1)
        else:
            prs = X_gen.mean(axis=1, keepdims=True)

        subgroups = np.array(
            [self.normalize_fitzpatrick(v) for v in meta["fitzpatrick_group"]],
            dtype=object,
        )
        # Encode string patient_ids deterministically to integer IDs for GroupKFold
        patient_codes, _ = pd.factorize(meta["patient_id"], sort=True)
        patient_ids = patient_codes.astype(np.int64)
        lesion_ids = meta["lesion_id"].astype(str).to_numpy(dtype=object)
        y = meta["y_malignant"].to_numpy(dtype=np.int64)

        clean_meta = pd.DataFrame(
            {
                "lesion_id": lesion_ids,
                "patient_id": patient_ids,
                "subgroup": subgroups,
                "y_malignant": y,
                "prs": prs[:, 0],
            }
        )
        return MultimodalClinicalCohort(
            d_img=int(X_img.shape[1]),
            d_gen=int(X_gen.shape[1]),
            seed=seed,
            n_patients=int(len(np.unique(patient_ids))),
            n_lesions=int(len(meta)),
            X_img=X_img,
            X_gen=X_gen,
            prs=prs,
            y=y,
            patient_ids=patient_ids,
            lesion_ids=lesion_ids,
            subgroups=subgroups,
            metadata=clean_meta,
        )
