"""Stage F: EXPLORATORY extension of stage D, added because naive and B both selected the lowest learning rate on the grid.
Lower learning rates, with and without three times the training length. Weight decay is each model's stage D choice."""
import csv, sys
from multiprocessing import Pool
import numpy as np
from corrective_ablation import *
CF = [(c, b, wd, lr, ep) for c, b, wd in (("Naive", 0, .18), ("Naive+B", 1, .018)) for lr, ep in ((.00175, 35), (.000875, 35), (.00175, 105))]
def job_f(s):
    c = generate_clinical_cohort(d_img=2048, seed=s); P = [np.zeros(c.n_lesions) for _ in CF]
    for fi, (tr, te) in enumerate(build_patient_grouped_folds(c.patient_ids, c.y, 5, s)):
        X, Xt = std(c.X_img[tr], c.X_img[te]); G, Gt = std(c.X_gen[tr], c.X_gen[te])
        for i, (_, b, wd, lr, ep) in enumerate(CF):
            m = FactorNet(2048, bool(b), False, False, hidden_dim=32, use_gate=False, lambda_mmo=0.0, batch_size=128, seed=s * 100 + fi, lr=lr, weight_decay=wd, epochs=ep)
            m.fit(X, G, c.y[tr]); P[i][te] = m.predict_proba(Xt, Gt)
    print(s, flush=True)
    return [dict(stage="F", cohort=s, cell=k[0], lr=k[3], wd=k[2], epochs=k[4], auroc=auc(c.y, p), brier=brier_score_loss(c.y, p)) for k, p in zip(CF, P)]
if __name__ == "__main__":
    with Pool(2) as p: rows = sum(p.imap(job_f, range(1001, 1021)), [])
    with open(OUT / "exploratory_F.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
