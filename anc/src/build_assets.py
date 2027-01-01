"""Figures, tables and number macros for the paper, all read from ../corrective/results. Nothing is typed by hand."""
import json; from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[1] / "results"; S = json.load(open(R / "summary.json")); SIM = json.load(open(R / "simulator_audit.json"))
b = pd.read_csv(R / "corrective_B.csv"); M = b.groupby("cell").mean(numeric_only=True); P = b.pivot(index="cohort", columns="cell", values="auroc")
from scipy import stats
def h(x): x = np.asarray(x); return stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
INK, MUT, BLUE, ORG, AQUA, GRID = "#191919", "#666666", "#257de0", "#f47230", "#00b894", "#e4e4e4"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9, "axes.edgecolor": MUT, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True})
LAB = lambda c: "None (naive)" if c == "Naive" else c.replace("Naive+", "").replace("+", " + ")
# Fig 1 factorial cells
cells = ["Naive"] + ["Naive+" + "+".join(k for k, v in zip("BSDW", f) if v) for f in np.ndindex(2, 2, 2, 2) if any(f)]
cells = sorted(cells, key=lambda c: P[c].mean()); fig, ax = plt.subplots(figsize=(6.3, 4.1))
for i, c in enumerate(cells):
    col = BLUE if "S" in c else ORG; ax.plot([P[c].mean() - h(P[c]), P[c].mean() + h(P[c])], [i, i], color=col, lw=2, solid_capstyle="round"); ax.plot(P[c].mean(), i, "o", ms=6.5, color=col, mec="white", mew=1)
for c, t, y in (("GenomicsLR", "Genotype only", 15.75), ("LateFusionSNP", "Late fusion", 15.75)):
    ax.axvline(P[c].mean(), color=MUT, lw=1, ls=(0, (4, 3))); ax.text(P[c].mean(), y, t, ha="center", va="bottom", fontsize=8.5, color=MUT)
ax.set_yticks(range(16)); ax.set_yticklabels([LAB(c) for c in cells]); ax.set_ylim(-.6, 15.7); ax.grid(axis="y", visible=False); ax.set_xlabel("AUROC, mean of 20 cohorts with 95% interval")
ax.plot([], [], "o-", color=BLUE, label="With input scaling (S)"); ax.plot([], [], "o-", color=ORG, label="Without input scaling"); ax.legend(frameon=False, loc="lower right", fontsize=8.5)
fig.tight_layout(); fig.savefig("fig1_factorial.pdf"); plt.close(fig)
# Fig 2 attribution
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.2), sharey=True); names = {"B": "Gradient balancing (B)", "S": "Input scaling (S)", "D": "Image decay (D)", "W": "Group weights (W)"}
for ax, (t, ttl) in zip(axs, (("add", "Added to naive"), ("main", "Factorial main effect"), ("loo", "Lost if removed from B+S+D+W"))):
    for i, k in enumerate("WDSB"):
        v = S["B_" + t][k]; ax.plot([v["lo"], v["hi"]], [i, i], color=BLUE, lw=2, solid_capstyle="round"); ax.plot(v["mean"], i, "o", ms=6.5, color=BLUE, mec="white", mew=1)
    ax.axvline(0, color=MUT, lw=.8); ax.set_title(ttl, fontsize=8.8); ax.set_yticks(range(4)); ax.set_yticklabels([names[k] for k in "WDSB"]); ax.set_ylim(-.5, 3.5); ax.grid(axis="y", visible=False); ax.set_xlim(-.04, .135); ax.set_xticks([0, .05, .1])
axs[1].set_xlabel("Change in AUROC (95% interval)"); fig.tight_layout(w_pad=.8); fig.savefig("fig2_attribution.pdf"); plt.close(fig)
# Fig 3 subgroup
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw=dict(width_ratios=[1, 1.75])); gs = ["FST I-II", "FST III-IV", "FST V-VI"]; x = np.arange(3)
axs[0].bar(x - .19, [SIM[g]["var_image_main"] for g in gs], .34, color=ORG, label="Image"); axs[0].bar(x + .19, [SIM[g]["var_genomic_main"] for g in gs], .34, color=BLUE, label="Genotype")
axs[0].set_xticks(x); axs[0].set_xticklabels(["I–II", "III–IV", "V–VI"]); axs[0].set_xlabel("Simulated Fitzpatrick group"); axs[0].set_ylabel("Variance of log-odds term"); axs[0].legend(frameon=False, fontsize=8.5, loc="upper left"); axs[0].grid(axis="x", visible=False); axs[0].set_title("(a) Signal written into the simulator", fontsize=8.8)
rows = [("ImageOnly", "Image only"), ("Naive", "Naive"), ("Naive+B", "B"), ("Naive+S", "S"), ("Naive+S+W", "S + W"), ("Naive+B+S+D+W", "B + S + D + W"), ("GenomicsLR", "Genotype only")][::-1]
for i, (c, l) in enumerate(rows):
    axs[1].plot([M.auc12[c], M.auc56[c]], [i, i], color=GRID, lw=2.5, zorder=1); axs[1].plot(M.auc12[c], i, "o", color=ORG, ms=6.5, mec="white", zorder=2); axs[1].plot(M.auc56[c], i, "s", color=BLUE, ms=6, mec="white", zorder=2)
axs[1].plot([], [], "o", color=ORG, label="FST I–II"); axs[1].plot([], [], "s", color=BLUE, label="FST V–VI"); axs[1].legend(frameon=False, fontsize=8.5, loc="lower left"); axs[1].set_ylim(-.5, 6.6)
axs[1].set_yticks(range(len(rows))); axs[1].set_yticklabels([l for _, l in rows]); axs[1].set_xlabel("AUROC within group"); axs[1].grid(axis="y", visible=False); axs[1].set_title("(b) Discrimination by group", fontsize=8.8)
fig.tight_layout(); fig.savefig("fig3_groups.pdf"); plt.close(fig)
# Macros
mac = {}; W = dict(zip("0123456789", "zero one two three four five six seven eight nine".split()))
def key(s): return "".join(W.get(ch, ch) if ch.isalnum() else "" for ch in s.replace("+", "P").replace(" - ", "Vs"))
f3 = lambda v: f"{v:.3f}".replace("-", "$-$"); 
def ff(v):
    d = 4 if abs(v["mean"]) < .0015 else 3
    return (f"{v['mean']:.{d}f} (95\\% CI {v['lo']:.{d}f} to {v['hi']:.{d}f})").replace("-", "$-$")
for c in M.index:
    for m in ("auroc", "brier", "gap", "auc12", "auc56", "perm_gen_patient", "perm_img", "raw_ratio", "sens12", "sens56"):
        if not np.isnan(M[m][c]): mac[key(f"{m}X{c}")] = f"{M[m][c]:.2f}" if m == "raw_ratio" else f3(M[m][c])
for t in ("add", "main", "loo"):
    for k in "BSDW": mac[key(f"{t}X{k}")] = ff(S["B_" + t][k])
mac["bundle"] = ff(S["B_bundle_minus_naive"])
for n in ("B_vs_genomicsLR", "B_vs_lateSNP", "B_pairs"):
    for k, v in S[n].items(): mac[key(n[2:] + "X" + k)] = ff(v)
for k in ("C", "D"):
    if k in S:
        for c, v in S[k].items():
            if c == "diffs":
                for q, z in v.items(): mac[key("DX" + q)] = ff(z)
            elif k == "D":
                for q in ("test", "gap", "ratio"): mac[key(f"DX{c}X{q}")] = f3(v[q]) if q != "ratio" else f"{v[q]:.2f}"
            else: mac[key("CX" + c)] = ff(v)
if (R / "corrective_C.csv").exists():
    c = pd.read_csv(R / "corrective_C.csv"); c = c[c.cell != "Oracle"].groupby(["cell", "d"]).mean(numeric_only=True)
    for (q, d), r in c.iterrows(): mac[key(f"CC{q}X{int(d)}Xauc")] = f3(r.auroc); mac[key(f"CC{q}X{int(d)}Xratio")] = f"{r.raw_ratio:.2f}"
if (R / "exploratory_E.csv").exists():
    e = pd.read_csv(R / "exploratory_E.csv").pivot(index="cohort", columns="cell", values="auroc")
    for q in e: mac[key("EX" + q)] = f3(e[q].mean())
    def cc(x): return ff(dict(mean=x.mean(), lo=x.mean() - h(x), hi=x.mean() + h(x)))
    mac["ElrVsS"] = cc(e.S_lr_only - P["Naive+S"]); mac["ElrVsNaive"] = cc(e.S_lr_only - P["Naive"]); mac["EinitVsNaive"] = cc(e.S_init_only - P["Naive"])
A = pd.read_csv(R / "corrective_A.csv"); A = A[A.recipe == "R1"].groupby("cell").mean(numeric_only=True)
mac["AfullRone"] = f"{A.auroc['Naive+B+S+D+W']:.4f}"; mac["AfullRonegap"] = f"{A.gap['Naive+B+S+D+W']:.4f}".replace("-", "$-$"); mac["AnobRone"] = f"{A.auroc['Naive+S+D+W']:.4f}"; mac["AnosRone"] = f"{A.auroc['Naive+B+D+W']:.4f}"
F = pd.read_csv(R / "exploratory_F.csv").groupby(["cell", "lr", "epochs"]).auroc.mean()
Dg = pd.read_csv(R / "corrective_D.csv"); mac["DBtopall"] = f3(Dg[Dg.cell == "Naive+B"].groupby("recipe").auroc.mean().max())
mac["FBtop"] = f3(F["Naive+B"].max()); mac["FBlow"] = f3(F["Naive+B"][.000875].max()); mac["FNtop"] = f3(F["Naive"].max())
Path("numbers.tex").write_text("% Generated from the result files\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
# Tables
f = lambda v, d=3: "--" if np.isnan(v) else (f"{v:.{d}f}".replace("-", "$-$"))
order = ["ImageOnly", "GenomicsLR", "GenomicsMLP", "LateFusionSNP", None] + ["Naive"] + ["Naive+" + "+".join(k for k, v in zip("BSDW", q) if v) for q in sorted((q for q in np.ndindex(2, 2, 2, 2) if any(q)), key=lambda q: (sum(q), [-z for z in q]))] + [None, "Gate", "Gate+B", "MMO", "MMO+B", "Gate+MMO+W", "Gate+MMO+W+B"]
nmz = {"ImageOnly": "Image only (MLP)", "GenomicsLR": "Genotype only (logistic)", "GenomicsMLP": "Genotype only (MLP)", "LateFusionSNP": "Late fusion, 68 SNPs"}
L = []
for c in order:
    if c is None: L.append("\\midrule"); continue
    r = M.loc[c]; L.append(f"{nmz.get(c, LAB(c))} & {f(r.auroc)} $\\pm$ {h(P[c]):.3f} & {f(r.brier)} & {f(r.perm_gen_patient)} & {f(r.perm_img)} & {f(r.raw_ratio, 2)} & {f(r.auc12)} & {f(r.auc56)} & {f(r.gap)} & {f(r.sens12, 2)} / {f(r.sens56, 2)} \\\\")
Path("table_main.tex").write_text("\n".join(L) + "\n")
print(len(mac), "macros")
