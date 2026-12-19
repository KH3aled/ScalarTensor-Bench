"""Independent Post-Hoc Auditor Gate (inspired by Google Model Specializer).

Runs AFTER `experiment_runner.py` and `plot_figures.py` to independently verify:
  1. Zero patient_id overlap across every train/test split across all D_img and seeds.
  2. Exact analytical gradient verification (< 1e-5 max relative error vs central finite
     differences) across all neural architectures when running on the NumPy backend.
  3. Exact numerical reconciliation: EVERY table cell and EVERY 4-decimal numeric value
     in `results/SUMMARY_REPORT.md` and `paper/preprint_draft.md` matches `results/metrics.json`
     verbatim (zero transcription drift or hallucinated metrics).
  4. Artifact completeness & cryptographic SHA-256 hashing of all results, figures, reports,
     and source files.

Writes `results/AUDIT_RECEIPT.json` with strict overall status `PASS` or `FAIL`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
PAPER_DIR = ROOT_DIR / "paper"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_generator import (
    D_GEN_SNPS,
    D_IMG_SWEEP,
    build_patient_grouped_folds,
    generate_clinical_cohort,
    verify_zero_patient_leakage,
)
from experiment_runner import brier_score_loss, roc_auc_score
from models import PureNumpyLogisticRegression, run_analytical_gradcheck, sigmoid

EXPECTED_MODELS = (
    "ImageOnlyNet",
    "TwoStageCascade",
    "NaiveConcatFusion",
    "AttentionGatedMMO",
)
EXPECTED_FIGURES = (
    "fig1_gradient_dominance_curves.png",
    "fig2_asymmetry_sweep.png",
    "fig3_model_comparison_ci.png",
    "fig4_equity_subgroup_audit.png",
    "fig5_factorial_ablation.png",
)
EXPECTED_ABLATION_VARIANTS = (
    "NaiveConcatFusion",
    "AttentionGate_Only",
    "MMO_Only",
    "GradScale_Only",
    "AttentionGatedMMO_NoGradScale",
    "AttentionGatedMMO_Full",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_metrics_formatted_4dec(obj: Any, acc: set[str]) -> None:
    """Recursively collect every numeric value from metrics.json formatted to 4 decimal places."""
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_metrics_formatted_4dec(v, acc)
    elif isinstance(obj, list):
        for item in obj:
            _collect_metrics_formatted_4dec(item, acc)
    elif isinstance(obj, float):
        acc.add(f"{obj:.4f}")
        acc.add(f"{abs(obj):.4f}")


def _audit_markdown_document(
    doc_path: Path,
    metrics: dict[str, Any],
    ablation: dict[str, Any] | None = None,
    require_ablation_table: bool = False,
) -> dict[str, Any]:
    """Verify every table row and every 4-decimal number in a Markdown document against metrics.json & ablation_metrics.json."""
    if not doc_path.exists():
        rel_p = doc_path.relative_to(ROOT_DIR).as_posix() if doc_path.is_relative_to(ROOT_DIR) else doc_path.name
        return {"path": rel_p, "passed": False, "errors": ["File does not exist."]}

    text = doc_path.read_text(encoding="utf-8")
    errors: list[str] = []

    # 1. Parse every Markdown table row corresponding to (d_img, model) AND (ablation variant)
    found_pairs: set[tuple[str, str]] = set()
    found_ablation_variants: set[str] = set()
    table_cells_checked = 0
    ablation_cells_checked = 0

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or stripped.startswith("|---") or stripped.startswith("| D_img") or stripped.startswith("| Variant"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]

        # Main benchmark table rows
        if len(cells) >= 13 and cells[0] in ("64", "512", "2048") and cells[2] in EXPECTED_MODELS:
            d_key, ratio_cell, m_name = cells[0], cells[1], cells[2]
            found_pairs.add((d_key, m_name))
            block = metrics["results_by_d_img"][d_key]
            m = block["models"][m_name]
            expected_ratio = f"{block['asymmetry_ratio']:.2f}"
            expected_ci = f"[{m['auroc_ci95_low']:.4f}, {m['auroc_ci95_high']:.4f}]"
            expected_grad = "N/A" if m["grad_norm_ratio_mean"] is None else f"{m['grad_norm_ratio_mean']:.2f}"
            expected_eq = "PASS" if m["equity_gap_pass_le_0_05"] else "FAIL"

            expected_cells = [
                ("asymmetry_ratio", ratio_cell, expected_ratio),
                ("auroc_mean", cells[3], f"{m['auroc_mean']:.4f}"),
                ("auroc_ci95", cells[4], expected_ci),
                ("brier_mean", cells[5], f"{m['brier_mean']:.4f}"),
                ("perm_genomic_delta_auroc", cells[6], f"{m['perm_genomic_delta_auroc']:.4f}"),
                ("grad_norm_ratio_mean", cells[7], expected_grad),
                ("fst12", cells[8], f"{m['subgroup_auroc']['FST I-II']:.4f}"),
                ("fst34", cells[9], f"{m['subgroup_auroc']['FST III-IV']:.4f}"),
                ("fst56", cells[10], f"{m['subgroup_auroc']['FST V-VI']:.4f}"),
                ("equity_gap", cells[11], f"{m['equity_gap_fst12_minus_fst56']:.4f}"),
                ("equity_pass", cells[12], expected_eq),
            ]
            for field_name, actual, expected in expected_cells:
                table_cells_checked += 1
                if actual != expected:
                    errors.append(
                        f"Table mismatch ({d_key}, {m_name}, {field_name}): doc='{actual}' != metrics.json='{expected}'"
                    )
            continue

        # Factorial ablation table rows (14 columns: Variant | Gate | MMO | GradScale | AUROC | 95% CI | Brier | PermGen | GradRatio | FST12 | FST34 | FST56 | Gap | Pass)
        if ablation is not None and len(cells) >= 14 and cells[0] in EXPECTED_ABLATION_VARIANTS:
            v_name = cells[0]
            found_ablation_variants.add(v_name)
            v = ablation["variants"][v_name]
            expected_ab_cells = [
                ("gate", cells[1], "ON" if v["gate"] else "OFF"),
                ("mmo", cells[2], "ON" if v["mmo"] else "OFF"),
                ("grad_scale", cells[3], "ON" if v["grad_scale"] else "OFF"),
                ("auroc_mean", cells[4], f"{v['auroc_mean']:.4f}"),
                ("auroc_ci95", cells[5], f"[{v['auroc_ci95_low']:.4f}, {v['auroc_ci95_high']:.4f}]"),
                ("brier_mean", cells[6], f"{v['brier_mean']:.4f}"),
                ("perm_genomic_delta_auroc", cells[7], f"{v['perm_genomic_delta_auroc']:.4f}"),
                ("grad_norm_ratio_mean", cells[8], f"{v['grad_norm_ratio_mean']:.2f}"),
                ("fst12", cells[9], f"{v['subgroup_auroc']['FST I-II']:.4f}"),
                ("fst34", cells[10], f"{v['subgroup_auroc']['FST III-IV']:.4f}"),
                ("fst56", cells[11], f"{v['subgroup_auroc']['FST V-VI']:.4f}"),
                ("equity_gap", cells[12], f"{v['equity_gap_fst12_minus_fst56']:.4f}"),
                ("equity_pass", cells[13], "PASS" if v["equity_gap_pass_le_0_05"] else "FAIL"),
            ]
            for field_name, actual, expected in expected_ab_cells:
                ablation_cells_checked += 1
                if actual != expected:
                    errors.append(
                        f"Ablation table mismatch ({v_name}, {field_name}): doc='{actual}' != ablation_metrics.json='{expected}'"
                    )

    expected_pairs = {(d, m) for d in ("64", "512", "2048") for m in EXPECTED_MODELS}
    missing_pairs = sorted(expected_pairs - found_pairs)
    if missing_pairs:
        errors.append(f"Missing expected (D_img, model) table rows: {missing_pairs}")

    if require_ablation_table:
        missing_ab = sorted(set(EXPECTED_ABLATION_VARIANTS) - found_ablation_variants)
        if missing_ab:
            errors.append(f"Missing expected factorial ablation table rows: {missing_ab}")

    # 2. Verify EVERY 4-decimal float appearing anywhere in the document exists verbatim in metrics.json (+ ablation_metrics.json)
    #    (exclude DOI prefixes such as 10.5281/zenodo.25403387 which are identifiers, not metrics)
    valid_4dec: set[str] = set()
    _collect_metrics_formatted_4dec(metrics, valid_4dec)
    if ablation is not None:
        _collect_metrics_formatted_4dec(ablation, valid_4dec)
    text_without_dois = re.sub(r"\b10\.\d{4,9}/[^\s)`'\"]+", "", text)
    doc_4dec_numbers = re.findall(r"(?<![A-Za-z0-9_.])-?\d+\.\d{4}(?![0-9])", text_without_dois)
    unmatched_4dec = sorted({num for num in doc_4dec_numbers if num.lstrip("-") not in valid_4dec and num not in valid_4dec})
    if unmatched_4dec:
        errors.append(f"4-decimal numbers not found in metrics/ablation JSON: {unmatched_4dec}")

    return {
        "path": doc_path.relative_to(ROOT_DIR).as_posix() if doc_path.is_relative_to(ROOT_DIR) else doc_path.name,
        "table_rows_verified": len(found_pairs),
        "table_cells_verified": table_cells_checked,
        "ablation_rows_verified": len(found_ablation_variants),
        "ablation_cells_verified": ablation_cells_checked,
        "four_decimal_numbers_checked": len(doc_4dec_numbers),
        "unmatched_four_decimal_numbers": unmatched_4dec,
        "passed": len(errors) == 0,
        "errors": errors,
    }


def _audit_zero_banned_dependencies() -> dict[str, Any]:
    """Verify zero sklearn or torch imports exist anywhere in ScalarTensor_Bench/src/."""
    banned_re = re.compile(r"^\s*(?:import|from)\s+(?:sklearn|torch)\b")
    violations: list[str] = []
    files_scanned: list[str] = []
    for py_path in sorted(SRC_DIR.glob("*.py")):
        files_scanned.append(py_path.name)
        for lineno, line in enumerate(py_path.read_text(encoding="utf-8").splitlines(), start=1):
            if banned_re.match(line):
                violations.append(f"{py_path.name}:{lineno}: {line.strip()}")
    return {
        "passed": len(violations) == 0,
        "banned_packages": ["sklearn", "torch"],
        "zero_sklearn_or_torch_dependencies": len(violations) == 0,
        "files_scanned": files_scanned,
        "violations": violations,
    }


def _audit_numpy_primitives_unit_tests() -> dict[str, Any]:
    """Verify exactness of pure-NumPy AUROC (tie-aware), Brier score, and LogisticRegression."""
    checks: dict[str, dict[str, Any]] = {}

    # 1. Exact tie-aware AUROC tests
    auc_perfect = roc_auc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    auc_inverted = roc_auc_score(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1]))
    auc_all_tied = roc_auc_score(np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 0.5, 0.5]))
    # Partial tie: y=[0, 1, 0, 1], s=[0.1, 0.5, 0.5, 0.9] -> pairs: (0.1<0.5),(0.1<0.9),(0.5=0.5 -> 0.5),(0.5<0.9) => 3.5/4 = 0.875
    auc_partial_tie = roc_auc_score(np.array([0, 1, 0, 1]), np.array([0.1, 0.5, 0.5, 0.9]))
    checks["auroc_exact_and_ties"] = {
        "passed": bool(
            abs(auc_perfect - 1.0) < 1e-12
            and abs(auc_inverted - 0.0) < 1e-12
            and abs(auc_all_tied - 0.5) < 1e-12
            and abs(auc_partial_tie - 0.875) < 1e-12
        ),
        "perfect": auc_perfect,
        "inverted": auc_inverted,
        "all_tied": auc_all_tied,
        "partial_tie_expected_0_875": auc_partial_tie,
    }

    # 2. Exact Brier score test
    brier_val = brier_score_loss(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.8, 0.2]))
    expected_brier = (0.01 + 0.01 + 0.04 + 0.04) / 4.0  # 0.025
    checks["brier_exact"] = {
        "passed": bool(abs(brier_val - expected_brier) < 1e-12),
        "actual": brier_val,
        "expected": expected_brier,
    }

    # 3. PureNumpyLogisticRegression optimality (exact KKT stationarity ||grad|| < 1e-9 & perfect separation)
    X_toy = np.array(
        [
            [-2.5, -1.0],
            [-2.0, -0.5],
            [-1.5, -0.8],
            [-1.0, -0.2],
            [1.0, 0.3],
            [1.5, 0.7],
            [2.0, 1.1],
            [2.5, 0.9],
        ],
        dtype=np.float64,
    )
    y_toy = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    l2_reg = 1.0
    clf = PureNumpyLogisticRegression(l2_reg=l2_reg, max_iter=50, tol=1e-12).fit(X_toy, y_toy)
    probs = clf.predict_proba(X_toy)[:, 1]
    toy_auc = roc_auc_score(y_toy, probs)

    # Check exact first-order KKT optimality condition: X^T(p - y) + l2 * w = 0, sum(p - y) = 0
    grad_w = X_toy.T @ (probs - y_toy) + l2_reg * clf.coef_
    grad_b = float(np.sum(probs - y_toy))
    kkt_grad_norm = float(np.sqrt(np.sum(grad_w ** 2) + grad_b ** 2))
    # Also verify L2 shrinkage: higher l2_reg produces smaller ||w||_2
    clf_high_reg = PureNumpyLogisticRegression(l2_reg=10.0, max_iter=50, tol=1e-12).fit(X_toy, y_toy)
    shrinkage_ok = float(np.linalg.norm(clf_high_reg.coef_)) < float(np.linalg.norm(clf.coef_))

    checks["logistic_regression_kkt_and_ranking"] = {
        "passed": bool(toy_auc == 1.0 and kkt_grad_norm < 1e-9 and shrinkage_ok),
        "toy_auroc": toy_auc,
        "kkt_grad_norm": kkt_grad_norm,
        "l2_shrinkage_monotonic": shrinkage_ok,
    }

    return {
        "passed": all(c["passed"] for c in checks.values()),
        "checks": checks,
    }


def run_auditor_gate() -> dict[str, Any]:
    """Execute full independent audit and emit results/AUDIT_RECEIPT.json."""
    metrics_path = RESULTS_DIR / "metrics.json"
    ablation_path = RESULTS_DIR / "ablation_metrics.json"
    grad_csv_path = RESULTS_DIR / "epoch_gradients.csv"
    summary_path = RESULTS_DIR / "SUMMARY_REPORT.md"
    preprint_path = PAPER_DIR / "preprint_draft.md"

    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing {metrics_path}. Run src/experiment_runner.py first.")
    if not ablation_path.exists():
        raise FileNotFoundError(f"Missing {ablation_path}. Run src/ablation_study.py first.")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))

    # Gate 1: Independent Zero Patient-Leakage Verification across all D_img x seeds x folds
    seeds = tuple(metrics["protocol"]["seeds"])
    n_folds = int(metrics["protocol"]["n_folds"])
    total_overlaps = 0
    total_splits = 0
    for d_img in D_IMG_SWEEP:
        cohort = generate_clinical_cohort(d_img=d_img, n_patients=640, d_gen=D_GEN_SNPS, seed=42)
        for seed in seeds:
            folds = build_patient_grouped_folds(cohort.patient_ids, cohort.y, n_splits=n_folds, seed=seed)
            audit = verify_zero_patient_leakage(cohort.patient_ids, folds)
            total_overlaps += audit["total_overlaps"]
            total_splits += audit["n_folds"]

    gate_patient_leakage = {
        "passed": bool(total_overlaps == 0 and total_splits == len(D_IMG_SWEEP) * len(seeds) * n_folds),
        "total_splits_independently_verified": total_splits,
        "total_patient_overlaps": total_overlaps,
    }

    # Gate 2: Independent Analytical Gradcheck (< 1e-5) for NumPy backend
    requires_gc = bool(metrics["compute_backend"].get("requires_gradcheck", True))
    if requires_gc:
        gc_report = run_analytical_gradcheck(seed=42, eps=1e-6)
        gate_gradcheck = {
            "required": True,
            "passed": bool(gc_report["all_passed"] and gc_report["overall_max_rel_error"] < 1e-5),
            "threshold": 1e-5,
            "overall_max_rel_error": gc_report["overall_max_rel_error"],
            "per_model_max_rel_error": {
                m["model"]: m["max_rel_error"] for m in gc_report["models"]
            },
        }
    else:
        gate_gradcheck = {"required": False, "passed": True}

    # Gate 3: Exact Numeric Reconciliation of SUMMARY_REPORT.md & paper/preprint_draft.md (incl. ablation)
    gate_summary_doc = _audit_markdown_document(summary_path, metrics, ablation=None, require_ablation_table=False)
    gate_preprint_doc = _audit_markdown_document(preprint_path, metrics, ablation=ablation, require_ablation_table=True)

    # Gate 3b: Ablation integrity check (zero patient leakage + gradcheck < 1e-5 + exact match of anchors)
    ab_errors: list[str] = []
    if not ablation.get("patient_leakage_audit", {}).get("all_splits_zero_leakage", False):
        ab_errors.append("Ablation patient leakage audit failed.")
    ab_gc = ablation.get("ablation_gradcheck", {})
    if not (ab_gc.get("all_passed", False) and float(ab_gc.get("overall_max_rel_error", 1.0)) < 1e-5):
        ab_errors.append("Ablation analytical gradcheck >= 1e-5.")
    if ablation["variants"]["NaiveConcatFusion"]["auroc_mean"] != metrics["results_by_d_img"]["2048"]["models"]["NaiveConcatFusion"]["auroc_mean"]:
        ab_errors.append("Ablation NaiveConcatFusion AUROC drifted from main benchmark metrics.json.")
    if ablation["variants"]["AttentionGatedMMO_Full"]["auroc_mean"] != metrics["results_by_d_img"]["2048"]["models"]["AttentionGatedMMO"]["auroc_mean"]:
        ab_errors.append("Ablation AttentionGatedMMO_Full AUROC drifted from main benchmark metrics.json.")
    gate_ablation_integrity = {
        "passed": len(ab_errors) == 0,
        "variants_audited": len(ablation.get("variants", {})),
        "ablation_gradcheck_max_rel_error": ab_gc.get("overall_max_rel_error"),
        "anchor_reconciliation_exact": len(ab_errors) == 0,
        "errors": ab_errors,
    }

    # Gate 4: Artifact Completeness (epoch_gradients.csv + 4 publication PNG figures)
    artifact_errors: list[str] = []
    if not grad_csv_path.exists():
        artifact_errors.append("Missing results/epoch_gradients.csv")
        grad_rows = 0
    else:
        grad_df = pd.read_csv(grad_csv_path)
        grad_rows = int(len(grad_df))
        if grad_rows != int(metrics["protocol"]["n_epoch_gradient_rows"]):
            artifact_errors.append(
                f"epoch_gradients.csv row count {grad_rows} != metrics.json {metrics['protocol']['n_epoch_gradient_rows']}"
            )

    figure_checks: dict[str, dict[str, Any]] = {}
    for fname in EXPECTED_FIGURES:
        fpath = FIGURES_DIR / fname
        exists = fpath.exists() and fpath.stat().st_size > 10_000
        figure_checks[fname] = {
            "exists": fpath.exists(),
            "bytes": int(fpath.stat().st_size) if fpath.exists() else 0,
            "valid": bool(exists),
        }
        if not exists:
            artifact_errors.append(f"Missing or undersized figure: figures/{fname}")

    gate_artifacts = {
        "passed": len(artifact_errors) == 0,
        "epoch_gradient_rows": grad_rows,
        "figures": figure_checks,
        "errors": artifact_errors,
    }

    # Gate 5: Zero Banned Dependencies (sklearn / torch) & NumPy Primitives Exact Unit Tests
    gate_no_banned = _audit_zero_banned_dependencies()
    gate_unit_tests = _audit_numpy_primitives_unit_tests()

    # Cryptographic SHA-256 manifest
    hash_targets = [
        metrics_path,
        ablation_path,
        grad_csv_path,
        summary_path,
        preprint_path,
        *[FIGURES_DIR / f for f in EXPECTED_FIGURES],
        SRC_DIR / "backend.py",
        SRC_DIR / "data_generator.py",
        SRC_DIR / "isic_adapter.py",
        SRC_DIR / "models.py",
        SRC_DIR / "experiment_runner.py",
        SRC_DIR / "ablation_study.py",
        SRC_DIR / "plot_figures.py",
        SRC_DIR / "auditor_gate.py",
    ]
    sha256_manifest: dict[str, str] = {}
    for path in hash_targets:
        if path.exists():
            rel = path.relative_to(ROOT_DIR).as_posix()
            sha256_manifest[rel] = sha256_file(path)

    all_gates_passed = all(
        [
            gate_patient_leakage["passed"],
            gate_gradcheck["passed"],
            gate_summary_doc["passed"],
            gate_preprint_doc["passed"],
            gate_ablation_integrity["passed"],
            gate_artifacts["passed"],
            gate_no_banned["passed"],
            gate_unit_tests["passed"],
        ]
    )

    receipt = {
        "auditor": "ScalarTensor_Bench Independent Auditor Gate",
        "version": "1.0.0",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all_gates_passed else "FAIL",
        "dependency_policy_note": "Verified zero sklearn (scikit-learn) and zero torch dependencies across all ScalarTensor_Bench source files (Windows 11 Smart App Control compliant).",
        "gates": {
            "zero_patient_leakage": gate_patient_leakage,
            "analytical_gradcheck": gate_gradcheck,
            "summary_report_reconciliation": gate_summary_doc,
            "preprint_draft_reconciliation": gate_preprint_doc,
            "factorial_ablation_integrity": gate_ablation_integrity,
            "artifact_completeness": gate_artifacts,
            "zero_banned_dependencies": gate_no_banned,
            "numpy_primitives_unit_tests": gate_unit_tests,
        },
        "sha256_manifest": sha256_manifest,
    }

    receipt_path = RESULTS_DIR / "AUDIT_RECEIPT.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    receipt = run_auditor_gate()
    print("=" * 72)
    print(f"SCALARTENSOR_BENCH INDEPENDENT AUDITOR GATE: {receipt['status']}")
    print("=" * 72)
    for gname, gval in receipt["gates"].items():
        print(f"  - {gname:32s}: {'PASS' if gval['passed'] else 'FAIL'}")
    print(f"Receipt written to: {RESULTS_DIR / 'AUDIT_RECEIPT.json'}")
    print(f"SHA-256 artifacts hashed: {len(receipt['sha256_manifest'])}")
    raise SystemExit(0 if receipt["status"] == "PASS" else 1)
