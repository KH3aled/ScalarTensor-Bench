"""Disentangling rerun for ScalarTensor-Bench v1.1.0 manuscript fix.
Reuses repo code verbatim; adds only AblationV11 which splits the
use_grad_scaling bundle (input_scale / wd_boost / grad_balance) into
independent toggles. Protocol copied from src/ablation_study.py:
cohort seed 42, D_img=2048, SEEDS=(42..46), 5 folds, fold-local
standardization, run_seed=seed*100+fold, subgroup weights for
Ablation nets (not Naive), aggregation = mean of per-seed OOF AUROC,
patient-clustered bootstrap CI via repo helper.
"""
import sys, json, time
sys.path.insert(0, "/workspace/scalartensor-final/repo-inspect/src")
import numpy as np
from models import AblationFusionNet, NaiveConcatFusion, AttentionGatedMMO
from data_generator import generate_clinical_cohort, build_patient_grouped_folds, verify_zero_patient_leakage, D_GEN_SNPS
from experiment_runner import (
    SEEDS, N_FOLDS, brier_score_loss, _safe_auroc,
    _compute_subgroup_weights, _bootstrap_auroc_ci_multi_seed,
    _permutation_genomic_delta_auroc,
)

print(f"SEEDS={SEEDS} N_FOLDS={N_FOLDS} D_GEN={D_GEN_SNPS}", flush=True)

class AblationV11(AblationFusionNet):
    def __init__(self, *a, input_scale=False, wd_boost=False, grad_balance=False, **kw):
        kw["use_grad_scaling"] = False
        super().__init__(*a, **kw)
        c = float(np.sqrt(max(1.0, float(self.d_img) / float(self.d_gen))))
        self.img_scale = (1.0 / c) if input_scale else 1.0
        self.wd_img = self.weight_decay * c if wd_boost else self.weight_decay
        self.use_grad_scaling = bool(grad_balance)  # fit() balancing flag

def run_variants(specs, label):
    """specs: list of (name, factory) where factory(run_seed) -> (model, use_sample_weights_bool)"""
    d_img = 2048
    cohort = generate_clinical_cohort(d_img=d_img, n_patients=640, d_gen=D_GEN_SNPS, seed=42)
    names = [n for n, _ in specs]
    seed_oof = {n: [] for n in names}
    fold_records = {n: [] for n in names}
    t0 = time.time()
    for seed in SEEDS:
        folds = build_patient_grouped_folds(cohort.patient_ids, cohort.y, n_splits=N_FOLDS, seed=seed)
        audit = verify_zero_patient_leakage(cohort.patient_ids, folds)
        assert audit["zero_patient_leakage"], audit
        oof = {n: np.zeros(cohort.n_lesions) for n in names}
        for fold_idx, (tr, te) in enumerate(folds):
            img_mu = cohort.X_img[tr].mean(0, keepdims=True); img_sd = cohort.X_img[tr].std(0, keepdims=True) + 1e-8
            Xtr = (cohort.X_img[tr] - img_mu) / img_sd; Xte = (cohort.X_img[te] - img_mu) / img_sd
            gen_mu = cohort.X_gen[tr].mean(0, keepdims=True); gen_sd = cohort.X_gen[tr].std(0, keepdims=True) + 1e-8
            Gtr = (cohort.X_gen[tr] - gen_mu) / gen_sd; Gte = (cohort.X_gen[te] - gen_mu) / gen_sd
            w = _compute_subgroup_weights(cohort.subgroups[tr])
            rs = seed * 100 + fold_idx
            for name, fac in specs:
                model, use_w = fac(rs)
                hist = model.fit(Xtr, Gtr, cohort.y[tr], sample_weights=w) if use_w else model.fit(Xtr, Gtr, cohort.y[tr])
                probs = model.predict_proba(Xte, Gte)
                oof[name][te] = probs
                base = _safe_auroc(cohort.y[te], probs)
                pd = _permutation_genomic_delta_auroc(
                    model_name=name, model=model, X_img_te=Xte, X_gen_te=Gte,
                    prs_te=cohort.prs[te], y_te=cohort.y[te], base_auroc=base, seed=rs)
                app = float(np.mean([h["grad_norm_ratio"] for h in hist])) if hist else float("nan")
                raw = float(np.mean([h.get("raw_grad_norm_ratio", h["grad_norm_ratio"]) for h in hist])) if hist else float("nan")
                fold_records[name].append((float(pd), app, raw))
            print(f"[{label}] seed={seed} fold={fold_idx} elapsed={time.time()-t0:.0f}s", flush=True)
        for n in names:
            seed_oof[n].append(oof[n])
    out = {}
    for n in names:
        oofs = seed_oof[n]
        seed_aurocs = [float(_safe_auroc(cohort.y, p)) for p in oofs]
        seed_briers = [float(brier_score_loss(cohort.y, p)) for p in oofs]
        ci_low, ci_high = _bootstrap_auroc_ci_multi_seed(cohort.y, oofs, cohort.patient_ids)
        sub = {}
        for g in ["FST I-II", "FST III-IV", "FST V-VI"]:
            vals = [float(_safe_auroc(cohort.y[cohort.subgroups == g], p[cohort.subgroups == g])) for p in oofs]
            sub[g] = round(float(np.mean(vals)), 4)
        gap_vals = [
            float(_safe_auroc(cohort.y[cohort.subgroups == "FST I-II"], p[cohort.subgroups == "FST I-II"])
                  - _safe_auroc(cohort.y[cohort.subgroups == "FST V-VI"], p[cohort.subgroups == "FST V-VI"]))
            for p in oofs]
        recs = fold_records[n]
        out[n] = {
            "auroc_mean": round(float(np.mean(seed_aurocs)), 4),
            "auroc_sd": round(float(np.std(seed_aurocs)), 4),
            "per_seed_auroc": [round(x, 4) for x in seed_aurocs],
            "auroc_ci95": [round(float(ci_low), 4), round(float(ci_high), 4)],
            "brier_mean": round(float(np.mean(seed_briers)), 4),
            "perm_delta_mean": round(float(np.mean([r[0] for r in recs])), 4),
            "grad_ratio_applied": round(float(np.mean([r[1] for r in recs])), 2),
            "grad_ratio_raw": round(float(np.mean([r[2] for r in recs])), 2),
            "subgroup_auroc": sub,
            "equity_gap": round(float(np.mean(gap_vals)), 4),
        }
        print(f"RESULT {label} {n}: AUROC={out[n]['auroc_mean']} CI={out[n]['auroc_ci95']} Brier={out[n]['brier_mean']} "
              f"perm={out[n]['perm_delta_mean']} appRatio={out[n]['grad_ratio_applied']} rawRatio={out[n]['grad_ratio_raw']} "
              f"gap={out[n]['equity_gap']} sub={sub} per_seed={out[n]['per_seed_auroc']}", flush=True)
    return out

def ablation_net(rs, input_scale, wd_boost, grad_balance, lr=0.016, wd=0.012, epochs=40):
    m = AblationV11(d_img=2048, d_gen=D_GEN_SNPS, hidden_dim=32, use_gate=False, lambda_mmo=0.0,
                    lr=lr, weight_decay=wd, epochs=epochs, batch_size=128, seed=rs,
                    input_scale=input_scale, wd_boost=wd_boost, grad_balance=grad_balance)
    return m, True

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    results = {}
    if mode in ("all", "verify"):
        specs_verify = [
            ("NaiveConcatFusion", lambda rs: (NaiveConcatFusion(d_img=2048, d_gen=D_GEN_SNPS, h_img=32, h_gen=24,
                lr=0.014, weight_decay=0.018, epochs=30, batch_size=128, seed=rs), False)),
            ("GradScale_Only_ORIGINAL", lambda rs: (AblationFusionNet(d_img=2048, d_gen=D_GEN_SNPS, hidden_dim=32,
                use_gate=False, lambda_mmo=0.0, use_grad_scaling=True, lr=0.016, weight_decay=0.012,
                epochs=40, batch_size=128, seed=rs), True)),
            ("AttentionGatedMMO_Full_ORIGINAL", lambda rs: (AttentionGatedMMO(d_img=2048, d_gen=D_GEN_SNPS, hidden_dim=32,
                lambda_mmo=0.06, lr=0.016, weight_decay=0.012, epochs=40, batch_size=128, seed=rs), True)),
        ]
        results["verify_original_cells"] = run_variants(specs_verify, "VERIFY")
    if mode in ("all", "disentangle"):
        specs = [
            ("None_scaled", lambda rs: ablation_net(rs, False, False, False)),
            ("InputScale_only", lambda rs: ablation_net(rs, True, False, False)),
            ("GradBalance_only", lambda rs: ablation_net(rs, False, False, True)),
            ("WDboost_only", lambda rs: ablation_net(rs, False, True, False)),
            ("InputScale_plus_GradBalance", lambda rs: ablation_net(rs, True, False, True)),
            ("FullBundle_replica", lambda rs: ablation_net(rs, True, True, True)),
        ]
        results["disentangle"] = run_variants(specs, "DISENTANGLE")
    out_path = f"/workspace/scalartensor-final/rerun-results-{mode}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"WROTE {out_path}", flush=True)
    print(json.dumps(results, indent=2), flush=True)
