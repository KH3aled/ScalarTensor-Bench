# ScalarTensor-Bench: corrected experiment

**The main claim of v1.0.0 is withdrawn.** v1.0.0 credited recovery of image-genotype fusion to gradient balancing. That ablation cell changed six settings at once. In a controlled experiment on 20 new synthetic cohorts, scaling the image input accounts for the gain, and gradient balancing adds nothing once inputs are scaled.

All data are synthetic. Nothing here is evidence about patients or clinical performance.

| File | Purpose |
|---|---|
| `PROTOCOL.md`, `PROTOCOL.sha256` | Design and decision rule, fixed before the corrected runs |
| `src/verify_key_cell.py` | Quick check of the central result |
| `src/corrective_ablation.py` | Stages A-D |
| `src/exploratory_E.py` | Learning-rate decomposition (exploratory, added later) |
| `src/exploratory_F.py` | Learning rates below the tuning grid (exploratory, added later) |
| `src/simulator_audit.py` | Signal the simulator assigns to each group |
| `src/analyse.py` | Applies the decision rule |
| `src/test_factor_net.py` | Equivalence and gradient tests |
| `src/data_generator.py`, `models.py`, `experiment_runner.py`, `backend.py` | Unchanged from v1.0.0 |
| `results/` | Per-cohort metrics, tables and out-of-fold predictions |

```bash
python -m pip install "numpy>=1.26" "pandas>=2.1" "scipy>=1.11"
python src/test_factor_net.py
python src/verify_key_cell.py
for s in B A C D; do python src/corrective_ablation.py $s 2; done   # about 90 minutes on 2 cores
python src/exploratory_E.py run
python src/exploratory_F.py
python src/simulator_audit.py
python src/analyse.py
```

Licence: MIT.
