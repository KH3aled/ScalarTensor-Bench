"""Stage E: EXPLORATORY, added after partial stage B results were seen (not in PROTOCOL.md).

Scaling the image input by c = 1/sqrt(D_img/D_gen) is, for a linear first layer trained by SGD with momentum, exactly
the same as leaving the input alone, shrinking the initial image weights by c and multiplying the loss-gradient step of
the image weights by c^2 (weight decay per step unchanged). This stage separates the two parts:
  S_lr_only   : loss-gradient step x c^2, initial function unchanged
  S_init_only : initial image weights x c, step unchanged
"""
import csv, sys, time
from multiprocessing import Pool
import numpy as np
from corrective_ablation import *


def fit_cell(kind, X, G, y, rs):
    r = np.sqrt(2048 / 68)
    m = FactorNet(2048, False, kind in ("S", "S_lr_only"), False, hidden_dim=32, use_gate=False, lambda_mmo=0.0, batch_size=128, seed=rs, **R0)
    if kind == "S_lr_only": m.params["W_img"] *= r
    if kind == "S_init_only": m.params["W_img"] /= r
    m.fit(X, G, y); return m


def check_identity():
    rng = np.random.default_rng(1); X = rng.normal(size=(256, 2048)); G = rng.normal(size=(256, 68)); y = rng.integers(0, 2, 256)
    c = 1 / np.sqrt(2048 / 68); kw = dict(hidden_dim=8, use_gate=False, lambda_mmo=0.0, batch_size=128, epochs=5, seed=3, lr=.014, weight_decay=.018)
    a = FactorNet(2048, False, True, False, **kw); b = FactorNet(2048, False, False, False, **kw); b.params["W_img"] *= c
    orig = b.backward
    def back(cache):
        g = orig(cache); wd = b.wd_img * b.params["W_img"]; g["W_img"] = c ** 2 * (g["W_img"] - wd) + wd; return g
    b.backward = back; a.fit(X, G, y); b.fit(X, G, y)
    d = np.abs(a.predict_proba(X, G) - b.predict_proba(X, G)).max(); assert d < 1e-10, d; return d


def job_e(s):
    c = generate_clinical_cohort(d_img=2048, seed=s); P = {k: np.zeros(c.n_lesions) for k in ("S_lr_only", "S_init_only")}
    for fi, (tr, te) in enumerate(build_patient_grouped_folds(c.patient_ids, c.y, 5, s)):
        X, Xt = std(c.X_img[tr], c.X_img[te]); G, Gt = std(c.X_gen[tr], c.X_gen[te])
        for k in P: P[k][te] = fit_cell(k, X, G, c.y[tr], s * 100 + fi).predict_proba(Xt, Gt)
    return [dict(stage="E", cohort=s, cell=k, auroc=auc(c.y, p), brier=brier_score_loss(c.y, p)) for k, p in P.items()]


if __name__ == "__main__":
    print("identity max |dp| =", check_identity(), flush=True)
    if len(sys.argv) > 1:
        with Pool(2) as p: rows = sum(p.imap(job_e, range(1001, 1021)), [])
        with open(OUT / "exploratory_E.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
