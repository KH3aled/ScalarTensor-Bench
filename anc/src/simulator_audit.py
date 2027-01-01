"""What the data generator builds in: variance of each log-odds term by skin-tone group, prevalence, cluster sizes."""
import sys, json; from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_generator as dg
def run(seed):
    cap = {}
    src = Path(dg.__file__).read_text().replace("    probs = _sigmoid(logits)\n", """    _cap.update(img=1.35*vis_reliability*vis_pigment_signal+0.75*vis_struct_signal, gen=1.25*gen_boost*gen_risk_lesion, inter=cross_modal_term, logits=logits, k=lesion_counts)
    probs = _sigmoid(logits)
""")
    ns = {"__name__": "dg_cap", "_cap": cap}
    import types; m = types.ModuleType("dg_cap"); m.__dict__["_cap"] = cap; sys.modules["dg_cap"] = m
    exec(compile(src, "dg_cap", "exec"), m.__dict__)
    c = m.generate_clinical_cohort(d_img=64, seed=seed); return c, cap
out = {}
c, cap = run(42); y = c.y
out["lesions_per_patient"] = {int(k): int((cap["k"] == k).sum()) for k in (2, 3, 4)}
for g in dg.SUBGROUPS:
    m = c.subgroups == g
    out[g] = dict(patients=int(len(np.unique(c.patient_ids[m]))), lesions=int(m.sum()), malignant=int(y[m].sum()), prevalence=round(float(y[m].mean()), 4))
V = {g: [] for g in dg.SUBGROUPS}; prev = []
for s in range(1001, 1021):
    c, cap = run(s); prev.append(c.y.mean())
    for g in dg.SUBGROUPS:
        m = c.subgroups == g; V[g].append([cap[k][m].var() for k in ("img", "gen", "inter")])
for g in V:
    v = np.mean(V[g], 0); out[g]["var_image_main"], out[g]["var_genomic_main"], out[g]["var_interaction"] = [round(float(x), 2) for x in v]
    out[g]["genomic_to_image_var"] = round(float(v[1] / v[0]), 2)
out["prevalence_20_cohorts"] = [round(float(min(prev)), 3), round(float(np.mean(prev)), 3), round(float(max(prev)), 3)]
R = Path(__file__).resolve().parents[1] / "results"; (R / "simulator_audit.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
