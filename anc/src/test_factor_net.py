"""FactorNet must equal the v1.0.0 AblationFusionNet bit for bit when all three toggles agree."""
import numpy as np
from corrective_ablation import FactorNet
from models import AblationFusionNet, _finite_diff_check_model
rng = np.random.default_rng(0); X = rng.normal(size=(300, 512)); G = rng.normal(size=(300, 68)); y = rng.integers(0, 2, 300)
for on in (False, True):
    for gate, mmo in ((False, 0.), (True, .06)):
        kw = dict(hidden_dim=16, use_gate=gate, lambda_mmo=mmo, epochs=3, seed=5)
        a = AblationFusionNet(512, use_grad_scaling=on, **kw); b = FactorNet(512, on, on, on, **kw)
        a.fit(X, G, y); b.fit(X, G, y); assert np.array_equal(a.predict_proba(X, G), b.predict_proba(X, G))
for f in ((0, 1, 0), (0, 0, 1), (1, 1, 0)):
    m = FactorNet(100, *map(bool, f), hidden_dim=8, seed=1); X1, G1, y1 = X[:16, :100], G[:16], y[:16]
    g = m.backward(m.forward_and_loss(X1, G1, y1)[2])
    r = _finite_diff_check_model("f", m.params, lambda: m.forward_and_loss(X1, G1, y1)[1], g); assert r["passed"], r
print("ok")
