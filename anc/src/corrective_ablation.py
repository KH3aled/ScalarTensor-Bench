"""Single-factor corrective ablation for ScalarTensor-Bench. See PROTOCOL.md.

Usage: python src/corrective_ablation.py {A,B,C,D} [n_workers]
Writes results/corrective_<stage>.csv (one row per cohort x split x cell) and .npz (out-of-fold probabilities).
"""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import csv, itertools, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_generator as dg
from data_generator import build_patient_grouped_folds, generate_clinical_cohort
from experiment_runner import _compute_subgroup_weights, brier_score_loss, roc_auc_score as auc
from models import AblationFusionNet, ImageOnlyNet, PureNumpyLogisticRegression, sigmoid

OUT = Path(__file__).resolve().parents[1] / "results"
R0 = dict(lr=0.014, weight_decay=0.018, epochs=35)
R1 = dict(lr=0.016, weight_decay=0.012, epochs=40)


class FactorNet(AblationFusionNet):
    """AblationFusionNet with the three mechanisms behind `use_grad_scaling` separated."""

    def __init__(self, d_img, balance, input_scale, wd_scale, input_mult=1.0, **kw):
        super().__init__(d_img=d_img, use_grad_scaling=balance, **kw)
        r = np.sqrt(max(1.0, d_img / self.d_gen))
        self.img_scale = (1.0 / r if input_scale else 1.0) * input_mult
        self.wd_img = self.weight_decay * (r if wd_scale else 1.0)


def name(b, s, d, w):
    return "+".join(["Naive"] + [k for k, v in zip("BSDW", (b, s, d, w)) if v])


def cells(stage):
    out = []
    fac = list(itertools.product((0, 1), repeat=4))
    if stage in "AB":
        for rn, rec in ((("R0", R0), ("R1", R1)) if stage == "A" else (("R0", R0),)):
            out += [dict(cell=name(*f), recipe=rn, d=2048, f=f, gate=0, mmo=0.0, rec=rec, mult=1.0) for f in fac]
        for nm, g, m, b, w in (("Gate", 1, 0, 0, 0), ("Gate+B", 1, 0, 1, 0), ("MMO", 0, .06, 0, 0),
                               ("MMO+B", 0, .06, 1, 0), ("Gate+MMO+W", 1, .06, 0, 1), ("Gate+MMO+W+B", 1, .06, 1, 1)):
            out.append(dict(cell=nm, recipe="R0", d=2048, f=(b, 0, 0, w), gate=g, mmo=m, rec=R0, mult=1.0))
    elif stage == "C":
        for d in (64, 512, 2048):
            for f in ((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)):
                out.append(dict(cell=name(*f), recipe="R0", d=d, f=f, gate=0, mmo=0.0, rec=R0, mult=1.0))
        for f in ((0, 0, 0, 0), (1, 0, 0, 0)):
            out.append(dict(cell=name(*f) + "|norm2048", recipe="R0", d=64, f=f, gate=0, mmo=0.0, rec=R0, mult=np.sqrt(32.0)))
    elif stage == "D":
        for f in ((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)):
            for lr in (.0035, .007, .014, .028):
                for wd in (.018, .06, .18):
                    out.append(dict(cell=name(*f), recipe=f"lr{lr}_wd{wd}", d=2048, f=f, gate=0, mmo=0.0,
                                    rec=dict(lr=lr, weight_decay=wd, epochs=35), mult=1.0))
    return out


def std(tr, te):
    m, s = tr.mean(0, keepdims=True), tr.std(0, keepdims=True) + 1e-8
    return (tr - m) / s, (te - m) / s


def pick_l2(X, y, pid, seed):
    grid = (1., 10., 30., 100., 300., 1000.)
    sc = np.zeros(len(grid))
    for tr, va in build_patient_grouped_folds(pid, y, 3, seed):
        for i, l in enumerate(grid):
            sc[i] += auc(y[va], PureNumpyLogisticRegression(l).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1])
    return grid[int(np.argmax(sc))]


def perm_patients(G, pid, rng):
    """Give every patient another patient's whole genotype vector."""
    u, first, inv = np.unique(pid, return_index=True, return_inverse=True)
    return G[first][rng.permutation(len(u))][inv]


def summarise(meta, p, folds_perm, c, ratio):
    y, sg = c.y, c.subgroups
    a, b = sg == "FST I-II", sg == "FST V-VI"
    thr = np.quantile(p[y == 0], 0.8)
    r = dict(meta, auroc=auc(y, p), brier=brier_score_loss(y, p), auc12=auc(y[a], p[a]),
             auc34=auc(y[sg == "FST III-IV"], p[sg == "FST III-IV"]), auc56=auc(y[b], p[b]),
             brier12=brier_score_loss(y[a], p[a]), brier56=brier_score_loss(y[b], p[b]),
             citl12=float(p[a].mean() - y[a].mean()), citl56=float(p[b].mean() - y[b].mean()),
             sens12=float((p[a & (y == 1)] > thr).mean()), sens56=float((p[b & (y == 1)] > thr).mean()),
             spec12=float((p[a & (y == 0)] <= thr).mean()), spec56=float((p[b & (y == 0)] <= thr).mean()),
             perm_gen_patient=np.mean(folds_perm[0]) if folds_perm[0] else np.nan,
             perm_gen_row=np.mean(folds_perm[1]) if folds_perm[1] else np.nan,
             perm_img=np.mean(folds_perm[2]) if folds_perm[2] else np.nan,
             raw_ratio=np.mean(ratio) if ratio else np.nan)
    r["gap"] = r["auc12"] - r["auc56"]
    return r


def job(a):
    stage, cseed, sseed, controls = a
    cl = cells(stage)
    cohorts, oracle = {}, None
    for d in sorted({c["d"] for c in cl}):
        cap = []
        orig = dg._sigmoid
        dg._sigmoid = lambda x: cap.append(orig(x)) or cap[-1]
        cohorts[d] = generate_clinical_cohort(d_img=d, seed=cseed)
        dg._sigmoid = orig
        oracle = cap[0]
    c0 = next(iter(cohorts.values()))
    n = c0.n_lesions
    folds = build_patient_grouped_folds(c0.patient_ids, c0.y, 5, sseed)
    names = [(c["cell"], c["recipe"], c["d"]) for c in cl]
    if controls:
        names += [(k, "ctl", 2048) for k in ("ImageOnly", "GenomicsLR", "GenomicsMLP", "LateFusionSNP")]
    P = {k: np.zeros(n) for k in names}
    PM = {k: ([], [], []) for k in names}
    RT = {k: [] for k in names}

    for fi, (tr, te) in enumerate(folds):
        rs = sseed * 100 + fi
        y = c0.y[tr]; yt = c0.y[te]
        G, Gt = std(c0.X_gen[tr], c0.X_gen[te])
        w = _compute_subgroup_weights(c0.subgroups[tr])
        X = {d: std(c.X_img[tr], c.X_img[te]) for d, c in cohorts.items()}

        def record(k, f, use_g=True, use_i=True):
            Xt = X[k[2]][1]
            p = f(Xt, Gt); P[k][te] = p; base = auc(yt, p)
            rng = np.random.default_rng(rs + 900)
            for _ in range(5):
                q = rng.permutation(len(te)); gp = perm_patients(Gt, c0.patient_ids[te], rng)
                if use_g:
                    PM[k][0].append(base - auc(yt, f(Xt, gp))); PM[k][1].append(base - auc(yt, f(Xt, Gt[q])))
                if use_i:
                    PM[k][2].append(base - auc(yt, f(Xt[q], Gt)))

        for c, k in zip(cl, names):
            b, s, dd, ww = c["f"]
            m = FactorNet(c["d"], bool(b), bool(s), bool(dd), input_mult=c["mult"], hidden_dim=32,
                          use_gate=bool(c["gate"]), lambda_mmo=c["mmo"], batch_size=128, seed=rs, **c["rec"])
            h = m.fit(X[c["d"]][0], G, y, sample_weights=w if ww else None)
            RT[k].append(np.mean([e["raw_grad_norm_ratio"] for e in h]))
            record(k, m.predict_proba)
        if controls:
            pid = c0.patient_ids[tr]; Xi, Xit = X[2048]
            im = ImageOnlyNet(2048, hidden_dim=32, batch_size=128, seed=rs, **R0); im.fit(Xi, y)
            record(("ImageOnly", "ctl", 2048), lambda a, g: im.predict_proba(a), use_g=False)
            l2 = pick_l2(G, y, pid, rs + 5)
            lr = PureNumpyLogisticRegression(l2).fit(G, y)
            record(("GenomicsLR", "ctl", 2048), lambda a, g: lr.predict_proba(g)[:, 1], use_i=False)
            gm = ImageOnlyNet(68, hidden_dim=32, batch_size=128, seed=rs, **R0); gm.fit(G, y)
            record(("GenomicsMLP", "ctl", 2048), lambda a, g: gm.predict_proba(g), use_i=False)
            oi, og = np.zeros(len(tr)), np.zeros(len(tr))
            for j, (a1, b1) in enumerate(build_patient_grouped_folds(pid, y, 3, rs + 7)):
                n1 = ImageOnlyNet(2048, hidden_dim=32, batch_size=128, seed=rs + 17 * (j + 1), **R0); n1.fit(Xi[a1], y[a1])
                oi[b1] = n1.predict_logits(Xi[b1])
                l1 = PureNumpyLogisticRegression(l2).fit(G[a1], y[a1]); og[b1] = G[b1] @ l1.coef_ + l1.intercept_
            st = PureNumpyLogisticRegression(1.0).fit(np.column_stack([oi, og]), y)
            record(("LateFusionSNP", "ctl", 2048),
                   lambda a, g: st.predict_proba(np.column_stack([im.predict_logits(a), g @ lr.coef_ + lr.intercept_]))[:, 1])
    rows = [summarise(dict(stage=stage, cohort=cseed, split=sseed, cell=k[0], recipe=k[1], d=k[2]), P[k], PM[k], c0, RT[k]) for k in names]
    rows.append(dict(stage=stage, cohort=cseed, split=sseed, cell="Oracle", recipe="ctl", d=0, auroc=auc(c0.y, oracle), brier=brier_score_loss(c0.y, oracle)))
    return rows, {f"{cseed}|{sseed}|{'|'.join(map(str, k))}": P[k].astype(np.float32) for k in names}


def main():
    stage = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    OUT.mkdir(exist_ok=True)
    if stage == "A":
        jobs = [("A", 42, s, True) for s in (42, 43, 44, 45, 46)]
    else:
        jobs = [(stage, c, c, stage == "B") for c in range(1001, 1021)]
    t = time.time(); rows, probs = [], {}
    with Pool(nw) as pool:
        for i, (r, p) in enumerate(pool.imap(job, jobs)):
            rows += r; probs.update(p); print(f"{stage} {i+1}/{len(jobs)} {time.time()-t:.0f}s", flush=True)
            with open(OUT / f"corrective_{stage}.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(OUT / f"corrective_{stage}_oof.npz", **probs)


if __name__ == "__main__":
    main()
