"""Quick check for the author: repeats the published 'GradScale_Only' cell with each mechanism switched off in turn.

Expected mean AUROC over split seeds 42-46 (v1.0.0 cohort and recipe):
  all on 0.7838 | balancing off 0.7838 | input scaling off 0.7483
"""
import numpy as np
from corrective_ablation import *
from experiment_runner import _compute_subgroup_weights
c = generate_clinical_cohort(d_img=2048, seed=42)
cells_ = {"all on (published cell)": (1, 1, 1), "gradient balancing off": (0, 1, 1), "input scaling off": (1, 0, 1)}
res = {k: [] for k in cells_}
for s in (42, 43, 44, 45, 46):
    p = {k: np.zeros(c.n_lesions) for k in cells_}
    for f, (tr, te) in enumerate(build_patient_grouped_folds(c.patient_ids, c.y, 5, s)):
        X, Xt = std(c.X_img[tr], c.X_img[te]); G, Gt = std(c.X_gen[tr], c.X_gen[te]); w = _compute_subgroup_weights(c.subgroups[tr])
        for k, (b, sc, d) in cells_.items():
            m = FactorNet(2048, bool(b), bool(sc), bool(d), hidden_dim=32, use_gate=False, lambda_mmo=0.0, batch_size=128, seed=s * 100 + f, **R1)
            m.fit(X, G, c.y[tr], sample_weights=w); p[k][te] = m.predict_proba(Xt, Gt)
    for k in p: res[k].append(auc(c.y, p[k]))
    print("split seed", s, "done", flush=True)
for k, v in res.items(): print(f"{k:28s} AUROC {np.mean(v):.4f}")
