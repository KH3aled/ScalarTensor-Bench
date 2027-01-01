"""Apply the PROTOCOL.md decision rule and write results/summary.json plus tables as CSV."""
import json, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(__file__).resolve().parents[1] / "results"
FAC = "BSDW"
nm = lambda f: "+".join(["Naive"] + [k for k, v in zip(FAC, f) if v])
def ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(mean=round(m, 7), lo=round(m - h, 7), hi=round(m + h, 7), n=len(x), wins=int((x > 0).sum()))
def factorial(P):
    """P: DataFrame unit x cell (AUROC). Returns main effects, leave-one-out losses, single additions."""
    cells = list(itertools.product((0, 1), repeat=4)); o = {"main": {}, "loo": {}, "add": {}}
    for i, k in enumerate(FAC):
        o["main"][k] = sum((1 if f[i] else -1) * P[nm(f)] for f in cells) / 8
        g = [1] * 4; g[i] = 0; o["loo"][k] = P[nm((1,) * 4)] - P[nm(g)]
        g = [0] * 4; g[i] = 1; o["add"][k] = P[nm(g)] - P["Naive"]
    return o
def main():
    S = {}
    b = pd.read_csv(R / "corrective_B.csv"); P = b.pivot(index="cohort", columns="cell", values="auroc")
    f = factorial(P); full = nm((1,) * 4)
    S["B_n"] = len(P)
    S["B_bundle_minus_naive"] = ci(P[full] - P["Naive"])
    for t in f: S["B_" + t] = {k: ci(v) for k, v in f[t].items()}
    S["B_main_B_minus"] = {k: ci(f["main"]["B"] - f["main"][k]) for k in "SDW"}
    S["B_loo_B_minus"] = {k: ci(f["loo"]["B"] - f["loo"][k]) for k in "SDW"}
    r1 = S["B_add"]["B"]["lo"] > 0 and S["B_add"]["B"]["mean"] >= .5 * S["B_bundle_minus_naive"]["mean"]
    r2 = all(v["lo"] > 0 for v in S["B_main_B_minus"].values()); r3 = all(v["lo"] > 0 for v in S["B_loo_B_minus"].values())
    ref1 = S["B_loo"]["B"]["hi"] < .01; ref2 = any(v["hi"] < 0 for v in S["B_main_B_minus"].values())
    S["rule"] = dict(sup1=bool(r1), sup2=bool(r2), sup3=bool(r3), ref_loo=bool(ref1), ref_main=bool(ref2),
                     verdict="SUPPORTED" if r1 and r2 and r3 else "REFUTED" if ref1 or ref2 else "INCONCLUSIVE")
    S["B_vs_genomicsLR"] = {c: ci(P[c] - P["GenomicsLR"]) for c in P if c != "GenomicsLR"}
    S["B_vs_lateSNP"] = {c: ci(P[c] - P["LateFusionSNP"]) for c in P if c != "LateFusionSNP"}
    S["B_pairs"] = {f"{x} - {y}": ci(P[x] - P[y]) for x, y in (("Gate", "Naive"), ("Gate+B", "Naive+B"), ("MMO", "Naive"),
        ("MMO+B", "Naive+B"), ("Gate+MMO+W+B", "Naive+B+W"), ("Gate+MMO+W+B", "Gate+MMO+W"), ("Naive+S", "Naive+B"), ("Naive+S+D", "Naive+B"), ("Naive+S+D", "Naive+B+S+D"))}
    num = [c for c in b.columns if c not in ("stage", "cohort", "split", "cell", "recipe", "d")]
    S["gap_B"] = {c: ci(g["gap"]) for c, g in b[b.cell != "Oracle"].groupby("cell")}
    b.groupby("cell")[num].mean().round(4).to_csv(R / "table_B_means.csv")
    if (R / "corrective_A.csv").exists():
        a = pd.read_csv(R / "corrective_A.csv"); a.groupby(["recipe", "cell"])[num].mean().round(4).to_csv(R / "table_A_means.csv")
        for rn in ("R0", "R1"):
            pa = a[a.recipe == rn].pivot(index="split", columns="cell", values="auroc"); fa = factorial(pa)
            S["A_" + rn] = {t: {k: round(v.mean(), 4) for k, v in fa[t].items()} for t in fa}
    if (R / "corrective_C.csv").exists():
        c = pd.read_csv(R / "corrective_C.csv"); c = c[c.cell != "Oracle"]
        c.groupby(["d", "cell"])[num].mean().round(4).to_csv(R / "table_C_means.csv")
        pc = c.assign(k=c.cell + "@" + c.d.astype(str)).pivot(index="cohort", columns="k", values="auroc")
        S["C"] = {f"{x} - {y}": ci(pc[x] - pc[y]) for x, y in (("Naive@2048", "Naive@64"), ("Naive@512", "Naive@64"), ("Naive|norm2048@64", "Naive@64"),
                 ("Naive+S@2048", "Naive@64"), ("Naive+B@2048", "Naive@64"), ("Naive+B|norm2048@64", "Naive|norm2048@64"))}
    if (R / "corrective_D.csv").exists():
        d = pd.read_csv(R / "corrective_D.csv"); d = d[d.cell != "Oracle"]; dev = d[d.cohort <= 1010]; tst = d[d.cohort > 1010]; S["D"] = {}; tt = {}
        for c in ("Naive", "Naive+B", "Naive+S"):
            best = dev[dev.cell == c].groupby("recipe").auroc.mean().idxmax()
            t = tst[(tst.cell == c) & (tst.recipe == best)].set_index("cohort"); tt[c] = t.auroc
            S["D"][c] = dict(best=best, dev=round(dev[(dev.cell == c) & (dev.recipe == best)].auroc.mean(), 4), test=round(t.auroc.mean(), 4), gap=round(t.gap.mean(), 4), ratio=round(t.raw_ratio.mean(), 2), brier=round(t.brier.mean(), 4))
        g = P.loc[P.index > 1010]
        S["D"]["diffs"] = {"B - Naive": ci(tt["Naive+B"] - tt["Naive"]), "S - Naive": ci(tt["Naive+S"] - tt["Naive"]), "B - S": ci(tt["Naive+B"] - tt["Naive+S"]),
             **{f"{c} - GenomicsLR": ci(tt[c] - g["GenomicsLR"]) for c in tt}, **{f"{c} - LateFusionSNP": ci(tt[c] - g["LateFusionSNP"]) for c in tt}}
        d.groupby(["cell", "recipe"]).auroc.mean().unstack().round(4).to_csv(R / "table_D_means.csv")
    (R / "summary.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))
main()
