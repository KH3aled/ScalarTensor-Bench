"""Four head-to-head clinical multimodal models implemented in vectorized NumPy.

All neural network architectures implement exact analytical backpropagation in float64
and expose a central finite-difference gradient verifier (`run_analytical_gradcheck`)
required by the Independent Auditor Gate (`max_rel_error < 1e-5`).

Models:
1. ImageOnlyNet        — Unimodal vision baseline
2. TwoStageCascade     — Image logit + scalar PRS via logistic regression (Section 5.4.3 falsification control)
3. NaiveConcatFusion   — Direct [h_img, h_gen] end-to-end multimodal concatenation
4. AttentionGatedMMO   — Genomic sigmoid gate z = sigma(W_g h_gen + b_g), h_gated = z * h_img,
                         Braman's Multimodal Orthogonalisation (MMO) smooth nuclear-norm loss,
                         balanced gradient scaling, and subgroup-balanced training weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from data_generator import build_patient_grouped_folds


class PureNumpyLogisticRegression:
    """Exact L2-regularized binary logistic regression via damped Newton-Raphson (IRLS).

    Avoids sklearn.linear_model -> _libsvm.pyd DLLs blocked by Windows Smart App Control
    while converging to machine precision (<1e-12 gradient norm) on low-D Stage-2 inputs.
    """

    def __init__(self, l2_reg: float = 1.0, max_iter: int = 50, tol: float = 1e-10) -> None:
        self.l2_reg = float(l2_reg)
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PureNumpyLogisticRegression":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
        theta = np.zeros(d + 1, dtype=np.float64)
        reg_diag = np.diag(np.concatenate([np.full(d, self.l2_reg), [0.0]]))

        for _ in range(self.max_iter):
            logits = Xb @ theta
            p = sigmoid(logits)
            grad = Xb.T @ (p - y) + reg_diag @ theta
            if float(np.linalg.norm(grad)) < self.tol:
                break
            w = np.clip(p * (1.0 - p), 1e-9, None)
            H = (Xb.T * w[None, :]) @ Xb + reg_diag + 1e-9 * np.eye(d + 1)
            step = np.linalg.solve(H, grad)
            theta -= step
            if float(np.linalg.norm(step)) < self.tol:
                break

        self.coef_ = theta[:d].copy()
        self.intercept_ = float(theta[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        X = np.asarray(X, dtype=np.float64)
        p1 = sigmoid(X @ self.coef_ + self.intercept_)
        return np.column_stack([1.0 - p1, p1])


# ---------------------------------------------------------------------------
# Smooth elementwise & nuclear-norm primitives with exact analytical gradients
# ---------------------------------------------------------------------------


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def silu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SiLU activation y = x * sigmoid(x) and exact derivative dy/dx."""
    s = sigmoid(x)
    y = x * s
    dy = s + y * (1.0 - s)
    return y, dy


def bce_with_logits(
    logits: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Weighted binary cross-entropy loss and exact dL/d(logits)."""
    # Stable softplus: max(z, 0) + log(1 + exp(-|z|))
    z = logits.reshape(-1)
    yt = y.reshape(-1).astype(np.float64)
    w = np.ones_like(yt) if sample_weights is None else sample_weights.reshape(-1).astype(np.float64)
    w_sum = float(np.sum(w)) + 1e-12

    loss_vec = np.maximum(z, 0.0) - z * yt + np.log1p(np.exp(-np.abs(z)))
    loss = float(np.sum(w * loss_vec) / w_sum)
    probs = sigmoid(z)
    dlogits = ((probs - yt) * w / w_sum).reshape(logits.shape)
    return loss, dlogits


def smooth_nuclear_norm_and_grad(A: np.ndarray, eps: float = 1e-4) -> tuple[float, np.ndarray]:
    """Smooth nuclear norm sum_i sqrt(sigma_i(A)^2 + eps^2) and exact gradient wrt A.

    Because g(sigma) = sqrt(sigma^2 + eps^2) is an even, smooth symmetric gauge function
    for eps > 0, its matrix gradient is globally smooth and exact via thin SVD:
        d/dA sum_i g(sigma_i) = U diag(sigma_i / sqrt(sigma_i^2 + eps^2)) V^T
    """
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    denom = np.sqrt(s * s + eps * eps)
    val = float(np.sum(denom))
    grad = (U * (s / denom)[None, :]) @ Vt
    return val, grad


def mmo_nuclear_loss_and_grad(
    H_img: np.ndarray,
    H_gen: np.ndarray,
    eps: float = 1e-4,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Braman et al. (2021) Multimodal Orthogonalisation (MMO) nuclear-norm loss.

    L_MMO = (1 / B) * ( ||H_img||_{*,eps} + ||H_gen||_{*,eps} - ||[H_img, H_gen]||_{*,eps} )

    By nuclear-norm subadditivity, L_MMO >= 0 with equality when the left singular
    subspaces of H_img and H_gen are orthogonal (zero cross-modal redundancy).
    """
    B = float(H_img.shape[0])
    d_img_h = H_img.shape[1]
    H_cat = np.concatenate([H_img, H_gen], axis=1)

    n_img, g_img = smooth_nuclear_norm_and_grad(H_img, eps=eps)
    n_gen, g_gen = smooth_nuclear_norm_and_grad(H_gen, eps=eps)
    n_cat, g_cat = smooth_nuclear_norm_and_grad(H_cat, eps=eps)

    loss = (n_img + n_gen - n_cat) / B
    dH_img = (g_img - g_cat[:, :d_img_h]) / B
    dH_gen = (g_gen - g_cat[:, d_img_h:]) / B
    return float(loss), dH_img, dH_gen


def _param_l2_norm(grads: dict[str, np.ndarray], keys: tuple[str, ...]) -> float:
    sq = sum(float(np.sum(grads[k] * grads[k])) for k in keys)
    return float(np.sqrt(sq + 1e-24))


# ---------------------------------------------------------------------------
# Model 1: ImageOnlyNet
# ---------------------------------------------------------------------------


class ImageOnlyNet:
    """Unimodal vision MLP baseline with exact analytical backpropagation."""

    def __init__(
        self,
        d_img: int,
        hidden_dim: int = 48,
        lr: float = 0.015,
        weight_decay: float = 2e-3,
        momentum: float = 0.9,
        epochs: int = 35,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.d_img = d_img
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "W_img": rng.normal(0.0, np.sqrt(1.0 / d_img), size=(d_img, hidden_dim)),
            "b_img": np.zeros((1, hidden_dim), dtype=np.float64),
            "W_out": rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, 1)),
            "b_out": np.zeros((1, 1), dtype=np.float64),
        }

    def forward_and_loss(
        self,
        X_img: np.ndarray,
        y: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None, dict[str, np.ndarray]]:
        z1 = X_img @ self.params["W_img"] + self.params["b_img"]
        h1, dh1 = silu(z1)
        logits = h1 @ self.params["W_out"] + self.params["b_out"]
        cache = {"X_img": X_img, "h1": h1, "dh1": dh1, "logits": logits}
        if y is None:
            return logits, None, cache

        bce, dlogits = bce_with_logits(logits, y, sample_weights=sample_weights)
        wd_loss = 0.5 * self.weight_decay * (
            float(np.sum(self.params["W_img"] ** 2)) + float(np.sum(self.params["W_out"] ** 2))
        )
        cache["dlogits"] = dlogits
        return logits, bce + wd_loss, cache

    def backward(self, cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        dlogits = cache["dlogits"]
        h1 = cache["h1"]
        dh1 = cache["dh1"]
        X_img = cache["X_img"]

        dW_out = h1.T @ dlogits + self.weight_decay * self.params["W_out"]
        db_out = np.sum(dlogits, axis=0, keepdims=True)
        dh = dlogits @ self.params["W_out"].T
        dz1 = dh * dh1
        dW_img = X_img.T @ dz1 + self.weight_decay * self.params["W_img"]
        db_img = np.sum(dz1, axis=0, keepdims=True)
        return {"W_img": dW_img, "b_img": db_img, "W_out": dW_out, "b_out": db_out}

    def fit(
        self,
        X_img: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        rng = np.random.default_rng(self.seed + 101)
        n = X_img.shape[0]
        vel = {k: np.zeros_like(v) for k, v in self.params.items()}
        history: list[dict[str, Any]] = []

        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(n)
            epoch_losses = []
            img_norms = []
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                w_b = None if sample_weights is None else sample_weights[idx]
                _, loss, cache = self.forward_and_loss(X_img[idx], y[idx], sample_weights=w_b)
                grads = self.backward(cache)
                epoch_losses.append(float(loss))
                img_norms.append(_param_l2_norm(grads, ("W_img", "b_img")))
                for k in self.params:
                    vel[k] = self.momentum * vel[k] + grads[k]
                    self.params[k] -= self.lr * vel[k]

            history.append(
                {
                    "epoch": epoch,
                    "loss": float(np.mean(epoch_losses)),
                    "grad_norm_img": float(np.mean(img_norms)),
                    "grad_norm_gen": 0.0,
                    "grad_norm_ratio": float("nan"),
                    "raw_grad_norm_ratio": float("nan"),
                }
            )
        return history

    def predict_logits(self, X_img: np.ndarray) -> np.ndarray:
        logits, _, _ = self.forward_and_loss(X_img, y=None)
        return logits.reshape(-1)

    def predict_proba(self, X_img: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_logits(X_img))


# ---------------------------------------------------------------------------
# Model 2: TwoStageCascade (Section 5.4.3 Falsification Control)
# ---------------------------------------------------------------------------


class TwoStageCascade:
    """Two-stage score-level fusion: ImageOnlyNet logit + scalar PRS via logistic regression.

    Uses internal patient-grouped out-of-fold image logits on the training split to fit
    Stage 2 cleanly without in-sample overfitting, then refits Stage 1 on the full
    training split for test-time inference.
    """

    def __init__(
        self,
        d_img: int,
        hidden_dim: int = 48,
        lr: float = 0.015,
        weight_decay: float = 2e-3,
        epochs: int = 35,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.d_img = d_img
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.image_net: ImageOnlyNet | None = None
        self.stage2_clf: PureNumpyLogisticRegression | None = None

    def fit(
        self,
        X_img: np.ndarray,
        prs: np.ndarray,
        y: np.ndarray,
        patient_ids: np.ndarray,
    ) -> list[dict[str, Any]]:
        # Internal 3-fold patient-grouped OOF logits to calibrate Stage 2 honestly
        oof_logits = np.zeros(len(y), dtype=np.float64)
        inner_folds = build_patient_grouped_folds(patient_ids, y, n_splits=3, seed=self.seed + 7)
        for inner_idx, (tr_i, va_i) in enumerate(inner_folds):
            sub_net = ImageOnlyNet(
                d_img=self.d_img,
                hidden_dim=self.hidden_dim,
                lr=self.lr,
                weight_decay=self.weight_decay,
                epochs=self.epochs,
                batch_size=self.batch_size,
                seed=self.seed + 17 * (inner_idx + 1),
            )
            sub_net.fit(X_img[tr_i], y[tr_i])
            oof_logits[va_i] = sub_net.predict_logits(X_img[va_i])

        X_stage2 = np.column_stack([oof_logits, prs.reshape(-1)])
        self.stage2_clf = PureNumpyLogisticRegression(l2_reg=1.0, max_iter=50)
        self.stage2_clf.fit(X_stage2, y)

        # Fit final Stage-1 image model on the entire training fold
        self.image_net = ImageOnlyNet(
            d_img=self.d_img,
            hidden_dim=self.hidden_dim,
            lr=self.lr,
            weight_decay=self.weight_decay,
            epochs=self.epochs,
            batch_size=self.batch_size,
            seed=self.seed,
        )
        history = self.image_net.fit(X_img, y)
        return history

    def predict_proba(self, X_img: np.ndarray, prs: np.ndarray) -> np.ndarray:
        assert self.image_net is not None and self.stage2_clf is not None
        img_logits = self.image_net.predict_logits(X_img)
        X_stage2 = np.column_stack([img_logits, prs.reshape(-1)])
        return self.stage2_clf.predict_proba(X_stage2)[:, 1]


# ---------------------------------------------------------------------------
# Model 3: NaiveConcatFusion (Direct [h_img, h_gen] End-to-End Training)
# ---------------------------------------------------------------------------


class NaiveConcatFusion:
    """Naive end-to-end multimodal concatenation without gradient balancing or MMO.

    Demonstrates the Scalar-Tensor Barrier: as D_img / D_gen rises from ~1:1 to ~30:1,
    image-branch gradient norms dominate genomic gradients, causing genomic under-utilization
    and overfitting to high-dimensional visual nuisance structure.
    """

    def __init__(
        self,
        d_img: int,
        d_gen: int = 68,
        h_img: int = 48,
        h_gen: int = 32,
        lr: float = 0.015,
        weight_decay: float = 2e-3,
        momentum: float = 0.9,
        epochs: int = 35,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.d_img = d_img
        self.d_gen = d_gen
        self.h_img = h_img
        self.h_gen = h_gen
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "W_img": rng.normal(0.0, np.sqrt(1.0 / d_img), size=(d_img, h_img)),
            "b_img": np.zeros((1, h_img), dtype=np.float64),
            "W_gen": rng.normal(0.0, np.sqrt(1.0 / d_gen), size=(d_gen, h_gen)),
            "b_gen": np.zeros((1, h_gen), dtype=np.float64),
            "W_out": rng.normal(0.0, np.sqrt(1.0 / (h_img + h_gen)), size=(h_img + h_gen, 1)),
            "b_out": np.zeros((1, 1), dtype=np.float64),
        }

    def forward_and_loss(
        self,
        X_img: np.ndarray,
        X_gen: np.ndarray,
        y: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None, dict[str, np.ndarray]]:
        z_img = X_img @ self.params["W_img"] + self.params["b_img"]
        h_img, dh_img = silu(z_img)

        z_gen = X_gen @ self.params["W_gen"] + self.params["b_gen"]
        h_gen, dh_gen = silu(z_gen)

        h_cat = np.concatenate([h_img, h_gen], axis=1)
        logits = h_cat @ self.params["W_out"] + self.params["b_out"]
        cache = {
            "X_img": X_img,
            "X_gen": X_gen,
            "h_img": h_img,
            "dh_img": dh_img,
            "h_gen": h_gen,
            "dh_gen": dh_gen,
            "h_cat": h_cat,
            "logits": logits,
        }
        if y is None:
            return logits, None, cache

        bce, dlogits = bce_with_logits(logits, y, sample_weights=sample_weights)
        wd_loss = 0.5 * self.weight_decay * (
            float(np.sum(self.params["W_img"] ** 2))
            + float(np.sum(self.params["W_gen"] ** 2))
            + float(np.sum(self.params["W_out"] ** 2))
        )
        cache["dlogits"] = dlogits
        return logits, bce + wd_loss, cache

    def backward(self, cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        dlogits = cache["dlogits"]
        h_cat = cache["h_cat"]

        dW_out = h_cat.T @ dlogits + self.weight_decay * self.params["W_out"]
        db_out = np.sum(dlogits, axis=0, keepdims=True)

        dh_cat = dlogits @ self.params["W_out"].T
        dh_img_in = dh_cat[:, : self.h_img]
        dh_gen_in = dh_cat[:, self.h_img :]

        dz_img = dh_img_in * cache["dh_img"]
        dW_img = cache["X_img"].T @ dz_img + self.weight_decay * self.params["W_img"]
        db_img = np.sum(dz_img, axis=0, keepdims=True)

        dz_gen = dh_gen_in * cache["dh_gen"]
        dW_gen = cache["X_gen"].T @ dz_gen + self.weight_decay * self.params["W_gen"]
        db_gen = np.sum(dz_gen, axis=0, keepdims=True)

        return {
            "W_img": dW_img,
            "b_img": db_img,
            "W_gen": dW_gen,
            "b_gen": db_gen,
            "W_out": dW_out,
            "b_out": db_out,
        }

    def fit(
        self,
        X_img: np.ndarray,
        X_gen: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        rng = np.random.default_rng(self.seed + 202)
        n = X_img.shape[0]
        vel = {k: np.zeros_like(v) for k, v in self.params.items()}
        history: list[dict[str, Any]] = []

        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(n)
            losses, norm_imgs, norm_gens, ratios = [], [], [], []
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                w_b = None if sample_weights is None else sample_weights[idx]
                _, loss, cache = self.forward_and_loss(
                    X_img[idx], X_gen[idx], y[idx], sample_weights=w_b
                )
                grads = self.backward(cache)
                g_img_n = _param_l2_norm(grads, ("W_img", "b_img"))
                g_gen_n = _param_l2_norm(grads, ("W_gen", "b_gen"))
                ratio = g_img_n / (g_gen_n + 1e-12)

                losses.append(float(loss))
                norm_imgs.append(g_img_n)
                norm_gens.append(g_gen_n)
                ratios.append(ratio)

                for k in self.params:
                    vel[k] = self.momentum * vel[k] + grads[k]
                    self.params[k] -= self.lr * vel[k]

            history.append(
                {
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "grad_norm_img": float(np.mean(norm_imgs)),
                    "grad_norm_gen": float(np.mean(norm_gens)),
                    "grad_norm_ratio": float(np.mean(ratios)),
                    "raw_grad_norm_ratio": float(np.mean(ratios)),
                }
            )
        return history

    def predict_proba(self, X_img: np.ndarray, X_gen: np.ndarray) -> np.ndarray:
        logits, _, _ = self.forward_and_loss(X_img, X_gen, y=None)
        return sigmoid(logits.reshape(-1))



# ---------------------------------------------------------------------------
# Model 4: AttentionGatedMMO (Genomic Sigmoid Gate + Braman MMO + Balanced Grad)
# ---------------------------------------------------------------------------


class AttentionGatedMMO:
    """Attention-Gated Multimodal Orthogonalisation Network (Candidate Bridge).

    Architecture:
      1. Visual projection (dimension-normalized):
           h_img = SiLU((X_img / sqrt(D_img / D_gen)) @ W_img + b_img)
      2. Genomic encoder:
           h_gen = SiLU(X_gen @ W_gen + b_gen)
      3. Genomic sigmoid attention gate (Chen et al., 2022):
           z = sigmoid(h_gen @ W_g + b_g)
           h_gated = z * h_img
      4. Classification head on [h_gated, h_gen] -> logit
      5. Braman et al. (2021) Multimodal Orthogonalisation (MMO) nuclear-norm loss:
           L_MMO = (||H_img||_{*,eps} + ||H_gen||_{*,eps} - ||[H_img, H_gen]||_{*,eps}) / B
      6. Balanced gradient scaling during optimization so ||grad_img||_2 / ||grad_gen||_2 ~ 1.0
         and inverse-subgroup training weights to protect FST V-VI equity.
    """

    def __init__(
        self,
        d_img: int,
        d_gen: int = 68,
        hidden_dim: int = 48,
        lambda_mmo: float = 0.08,
        mmo_eps: float = 1e-4,
        lr: float = 0.012,
        weight_decay: float = 3e-3,
        momentum: float = 0.9,
        epochs: int = 45,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.d_img = d_img
        self.d_gen = d_gen
        self.hidden_dim = hidden_dim
        self.lambda_mmo = lambda_mmo
        self.mmo_eps = mmo_eps
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        # Dimension-aware input scaling balances visual tensor variance across D_img sweep
        self.img_scale = 1.0 / np.sqrt(max(1.0, float(d_img) / float(d_gen)))
        # Stronger L2 shrinkage on high-dimensional visual weights prevents nuisance memorization
        self.wd_img = weight_decay * np.sqrt(max(1.0, float(d_img) / float(d_gen)))

        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "W_img": rng.normal(0.0, np.sqrt(1.0 / d_img), size=(d_img, hidden_dim)),
            "b_img": np.zeros((1, hidden_dim), dtype=np.float64),
            "W_gen": rng.normal(0.0, np.sqrt(1.0 / d_gen), size=(d_gen, hidden_dim)),
            "b_gen": np.zeros((1, hidden_dim), dtype=np.float64),
            "W_g": rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, hidden_dim)),
            "b_g": np.zeros((1, hidden_dim), dtype=np.float64),
            "W_out": rng.normal(0.0, np.sqrt(1.0 / (2 * hidden_dim)), size=(2 * hidden_dim, 1)),
            "b_out": np.zeros((1, 1), dtype=np.float64),
        }

    def forward_and_loss(
        self,
        X_img: np.ndarray,
        X_gen: np.ndarray,
        y: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None, dict[str, np.ndarray]]:
        X_img_s = X_img * self.img_scale
        u_img = X_img_s @ self.params["W_img"] + self.params["b_img"]
        h_img, dh_img = silu(u_img)

        u_gen = X_gen @ self.params["W_gen"] + self.params["b_gen"]
        h_gen, dh_gen = silu(u_gen)

        g_pre = h_gen @ self.params["W_g"] + self.params["b_g"]
        z_gate = sigmoid(g_pre)
        h_gated = z_gate * h_img

        h_fused = np.concatenate([h_gated, h_gen], axis=1)
        logits = h_fused @ self.params["W_out"] + self.params["b_out"]

        cache: dict[str, np.ndarray] = {
            "X_img_s": X_img_s,
            "X_gen": X_gen,
            "h_img": h_img,
            "dh_img": dh_img,
            "h_gen": h_gen,
            "dh_gen": dh_gen,
            "z_gate": z_gate,
            "h_gated": h_gated,
            "h_fused": h_fused,
            "logits": logits,
        }
        if y is None:
            return logits, None, cache

        bce, dlogits = bce_with_logits(logits, y, sample_weights=sample_weights)
        mmo_val, dH_img_mmo, dH_gen_mmo = mmo_nuclear_loss_and_grad(
            h_img, h_gen, eps=self.mmo_eps
        )
        wd_loss = (
            0.5 * self.wd_img * float(np.sum(self.params["W_img"] ** 2))
            + 0.5
            * self.weight_decay
            * (
                float(np.sum(self.params["W_gen"] ** 2))
                + float(np.sum(self.params["W_g"] ** 2))
                + float(np.sum(self.params["W_out"] ** 2))
            )
        )
        total_loss = bce + self.lambda_mmo * mmo_val + wd_loss
        cache["dlogits"] = dlogits
        cache["dH_img_mmo"] = dH_img_mmo
        cache["dH_gen_mmo"] = dH_gen_mmo
        return logits, float(total_loss), cache

    def backward(self, cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        dlogits = cache["dlogits"]
        h_fused = cache["h_fused"]
        h_img = cache["h_img"]
        h_gen = cache["h_gen"]
        z_gate = cache["z_gate"]
        H = self.hidden_dim

        # Head
        dW_out = h_fused.T @ dlogits + self.weight_decay * self.params["W_out"]
        db_out = np.sum(dlogits, axis=0, keepdims=True)
        dh_fused = dlogits @ self.params["W_out"].T
        dh_gated = dh_fused[:, :H]
        dh_gen_direct = dh_fused[:, H:]

        # Gate path: h_gated = z_gate * h_img
        dh_img_total = dh_gated * z_gate + self.lambda_mmo * cache["dH_img_mmo"]
        dz_gate = dh_gated * h_img
        dg_pre = dz_gate * z_gate * (1.0 - z_gate)

        dW_g = h_gen.T @ dg_pre + self.weight_decay * self.params["W_g"]
        db_g = np.sum(dg_pre, axis=0, keepdims=True)

        # Genomic branch receives direct head grad + gate grad + MMO grad
        dh_gen_total = (
            dh_gen_direct
            + dg_pre @ self.params["W_g"].T
            + self.lambda_mmo * cache["dH_gen_mmo"]
        )
        du_gen = dh_gen_total * cache["dh_gen"]
        dW_gen = cache["X_gen"].T @ du_gen + self.weight_decay * self.params["W_gen"]
        db_gen = np.sum(du_gen, axis=0, keepdims=True)

        # Image branch
        du_img = dh_img_total * cache["dh_img"]
        dW_img = cache["X_img_s"].T @ du_img + self.wd_img * self.params["W_img"]
        db_img = np.sum(du_img, axis=0, keepdims=True)

        return {
            "W_img": dW_img,
            "b_img": db_img,
            "W_gen": dW_gen,
            "b_gen": db_gen,
            "W_g": dW_g,
            "b_g": db_g,
            "W_out": dW_out,
            "b_out": db_out,
        }

    def fit(
        self,
        X_img: np.ndarray,
        X_gen: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        rng = np.random.default_rng(self.seed + 303)
        n = X_img.shape[0]
        vel = {k: np.zeros_like(v) for k, v in self.params.items()}
        img_keys = ("W_img", "b_img")
        gen_keys = ("W_gen", "b_gen", "W_g", "b_g")
        history: list[dict[str, Any]] = []

        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(n)
            losses, bal_img_norms, bal_gen_norms, bal_ratios, raw_ratios = [], [], [], [], []

            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                w_b = None if sample_weights is None else sample_weights[idx]
                _, loss, cache = self.forward_and_loss(
                    X_img[idx], X_gen[idx], y[idx], sample_weights=w_b
                )
                grads = self.backward(cache)

                raw_img_n = _param_l2_norm(grads, img_keys)
                raw_gen_n = _param_l2_norm(grads, gen_keys)
                raw_ratio = raw_img_n / (raw_gen_n + 1e-12)

                # Balanced Gradient Scaling: rescale image and genomic branch gradients
                # to their geometric mean norm so neither modality starves the other.
                target_norm = float(np.sqrt(raw_img_n * raw_gen_n + 1e-24))
                scale_img = float(np.clip(target_norm / (raw_img_n + 1e-12), 0.1, 10.0))
                scale_gen = float(np.clip(target_norm / (raw_gen_n + 1e-12), 0.1, 10.0))

                applied_grads = dict(grads)
                for k in img_keys:
                    applied_grads[k] = grads[k] * scale_img
                for k in gen_keys:
                    applied_grads[k] = grads[k] * scale_gen

                bal_img_n = _param_l2_norm(applied_grads, img_keys)
                bal_gen_n = _param_l2_norm(applied_grads, gen_keys)
                bal_ratio = bal_img_n / (bal_gen_n + 1e-12)

                losses.append(float(loss))
                bal_img_norms.append(bal_img_n)
                bal_gen_norms.append(bal_gen_n)
                bal_ratios.append(bal_ratio)
                raw_ratios.append(raw_ratio)

                for k in self.params:
                    vel[k] = self.momentum * vel[k] + applied_grads[k]
                    self.params[k] -= self.lr * vel[k]

            history.append(
                {
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "grad_norm_img": float(np.mean(bal_img_norms)),
                    "grad_norm_gen": float(np.mean(bal_gen_norms)),
                    "grad_norm_ratio": float(np.mean(bal_ratios)),
                    "raw_grad_norm_ratio": float(np.mean(raw_ratios)),
                }
            )
        return history

    def predict_proba(self, X_img: np.ndarray, X_gen: np.ndarray) -> np.ndarray:
        logits, _, _ = self.forward_and_loss(X_img, X_gen, y=None)
        return sigmoid(logits.reshape(-1))


# ---------------------------------------------------------------------------
# Configurable Factorial Ablation Network (Gate x MMO x Balanced Grad Scaling)
# ---------------------------------------------------------------------------


class AblationFusionNet:
    """Configurable multimodal architecture for exact factorial ablation at D_img = 2048.

    Independently toggles the three architectural mechanisms of AttentionGatedMMO:
      - use_gate:         genomic sigmoid gate z = sigmoid(W_g h_gen + b_g), h_gated = z * h_img
                          (when False, concatenates [h_img, h_gen] directly without gating)
      - lambda_mmo:       Braman MMO smooth nuclear-norm loss weight (>0 enables MMO; 0 disables)
      - use_grad_scaling: geometric-mean balanced gradient scaling + dimension-aware visual scaling
                          (when False, raw unscaled visual gradients backpropagate directly)
    """

    def __init__(
        self,
        d_img: int,
        d_gen: int = 68,
        hidden_dim: int = 32,
        use_gate: bool = True,
        lambda_mmo: float = 0.06,
        use_grad_scaling: bool = True,
        mmo_eps: float = 1e-4,
        lr: float = 0.016,
        weight_decay: float = 0.012,
        momentum: float = 0.9,
        epochs: int = 40,
        batch_size: int = 128,
        seed: int = 42,
    ) -> None:
        self.d_img = d_img
        self.d_gen = d_gen
        self.hidden_dim = hidden_dim
        self.use_gate = bool(use_gate)
        self.lambda_mmo = float(lambda_mmo)
        self.use_grad_scaling = bool(use_grad_scaling)
        self.mmo_eps = mmo_eps
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        if self.use_grad_scaling:
            self.img_scale = 1.0 / np.sqrt(max(1.0, float(d_img) / float(d_gen)))
            self.wd_img = weight_decay * np.sqrt(max(1.0, float(d_img) / float(d_gen)))
        else:
            self.img_scale = 1.0
            self.wd_img = weight_decay

        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "W_img": rng.normal(0.0, np.sqrt(1.0 / d_img), size=(d_img, hidden_dim)),
            "b_img": np.zeros((1, hidden_dim), dtype=np.float64),
            "W_gen": rng.normal(0.0, np.sqrt(1.0 / d_gen), size=(d_gen, hidden_dim)),
            "b_gen": np.zeros((1, hidden_dim), dtype=np.float64),
        }
        if self.use_gate:
            self.params["W_g"] = rng.normal(
                0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, hidden_dim)
            )
            self.params["b_g"] = np.zeros((1, hidden_dim), dtype=np.float64)
        self.params["W_out"] = rng.normal(
            0.0, np.sqrt(1.0 / (2 * hidden_dim)), size=(2 * hidden_dim, 1)
        )
        self.params["b_out"] = np.zeros((1, 1), dtype=np.float64)

    def forward_and_loss(
        self,
        X_img: np.ndarray,
        X_gen: np.ndarray,
        y: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None, dict[str, np.ndarray]]:
        X_img_s = X_img * self.img_scale
        u_img = X_img_s @ self.params["W_img"] + self.params["b_img"]
        h_img, dh_img = silu(u_img)

        u_gen = X_gen @ self.params["W_gen"] + self.params["b_gen"]
        h_gen, dh_gen = silu(u_gen)

        if self.use_gate:
            g_pre = h_gen @ self.params["W_g"] + self.params["b_g"]
            z_gate = sigmoid(g_pre)
            h_vis_fused = z_gate * h_img
        else:
            z_gate = np.ones_like(h_img)
            h_vis_fused = h_img

        h_fused = np.concatenate([h_vis_fused, h_gen], axis=1)
        logits = h_fused @ self.params["W_out"] + self.params["b_out"]

        cache: dict[str, np.ndarray] = {
            "X_img_s": X_img_s,
            "X_gen": X_gen,
            "h_img": h_img,
            "dh_img": dh_img,
            "h_gen": h_gen,
            "dh_gen": dh_gen,
            "z_gate": z_gate,
            "h_fused": h_fused,
            "logits": logits,
        }
        if y is None:
            return logits, None, cache

        bce, dlogits = bce_with_logits(logits, y, sample_weights=sample_weights)
        if self.lambda_mmo > 0.0:
            mmo_val, dH_img_mmo, dH_gen_mmo = mmo_nuclear_loss_and_grad(
                h_img, h_gen, eps=self.mmo_eps
            )
        else:
            mmo_val = 0.0
            dH_img_mmo = np.zeros_like(h_img)
            dH_gen_mmo = np.zeros_like(h_gen)

        wd_other = float(np.sum(self.params["W_gen"] ** 2)) + float(
            np.sum(self.params["W_out"] ** 2)
        )
        if self.use_gate:
            wd_other += float(np.sum(self.params["W_g"] ** 2))
        wd_loss = 0.5 * self.wd_img * float(np.sum(self.params["W_img"] ** 2)) + 0.5 * self.weight_decay * wd_other
        total_loss = bce + self.lambda_mmo * mmo_val + wd_loss
        cache["dlogits"] = dlogits
        cache["dH_img_mmo"] = dH_img_mmo
        cache["dH_gen_mmo"] = dH_gen_mmo
        return logits, float(total_loss), cache

    def backward(self, cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        dlogits = cache["dlogits"]
        h_fused = cache["h_fused"]
        h_img = cache["h_img"]
        h_gen = cache["h_gen"]
        z_gate = cache["z_gate"]
        H = self.hidden_dim

        dW_out = h_fused.T @ dlogits + self.weight_decay * self.params["W_out"]
        db_out = np.sum(dlogits, axis=0, keepdims=True)
        dh_fused = dlogits @ self.params["W_out"].T
        dh_vis_fused = dh_fused[:, :H]
        dh_gen_direct = dh_fused[:, H:]

        grads: dict[str, np.ndarray] = {"W_out": dW_out, "b_out": db_out}

        if self.use_gate:
            dh_img_total = dh_vis_fused * z_gate + self.lambda_mmo * cache["dH_img_mmo"]
            dz_gate = dh_vis_fused * h_img
            dg_pre = dz_gate * z_gate * (1.0 - z_gate)
            grads["W_g"] = h_gen.T @ dg_pre + self.weight_decay * self.params["W_g"]
            grads["b_g"] = np.sum(dg_pre, axis=0, keepdims=True)
            dh_gen_total = (
                dh_gen_direct
                + dg_pre @ self.params["W_g"].T
                + self.lambda_mmo * cache["dH_gen_mmo"]
            )
        else:
            dh_img_total = dh_vis_fused + self.lambda_mmo * cache["dH_img_mmo"]
            dh_gen_total = dh_gen_direct + self.lambda_mmo * cache["dH_gen_mmo"]

        du_gen = dh_gen_total * cache["dh_gen"]
        grads["W_gen"] = cache["X_gen"].T @ du_gen + self.weight_decay * self.params["W_gen"]
        grads["b_gen"] = np.sum(du_gen, axis=0, keepdims=True)

        du_img = dh_img_total * cache["dh_img"]
        grads["W_img"] = cache["X_img_s"].T @ du_img + self.wd_img * self.params["W_img"]
        grads["b_img"] = np.sum(du_img, axis=0, keepdims=True)
        return grads

    def fit(
        self,
        X_img: np.ndarray,
        X_gen: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        rng = np.random.default_rng(self.seed + 303)
        n = X_img.shape[0]
        vel = {k: np.zeros_like(v) for k, v in self.params.items()}
        img_keys = ("W_img", "b_img")
        gen_keys = ("W_gen", "b_gen", "W_g", "b_g") if self.use_gate else ("W_gen", "b_gen")
        history: list[dict[str, Any]] = []

        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(n)
            losses, app_img_norms, app_gen_norms, app_ratios, raw_ratios = [], [], [], [], []
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                w_b = None if sample_weights is None else sample_weights[idx]
                _, loss, cache = self.forward_and_loss(
                    X_img[idx], X_gen[idx], y[idx], sample_weights=w_b
                )
                grads = self.backward(cache)
                raw_img_n = _param_l2_norm(grads, img_keys)
                raw_gen_n = _param_l2_norm(grads, gen_keys)
                raw_ratio = raw_img_n / (raw_gen_n + 1e-12)

                applied_grads = dict(grads)
                if self.use_grad_scaling:
                    target_norm = float(np.sqrt(raw_img_n * raw_gen_n + 1e-24))
                    scale_img = float(np.clip(target_norm / (raw_img_n + 1e-12), 0.1, 10.0))
                    scale_gen = float(np.clip(target_norm / (raw_gen_n + 1e-12), 0.1, 10.0))
                    for k in img_keys:
                        applied_grads[k] = grads[k] * scale_img
                    for k in gen_keys:
                        applied_grads[k] = grads[k] * scale_gen

                app_img_n = _param_l2_norm(applied_grads, img_keys)
                app_gen_n = _param_l2_norm(applied_grads, gen_keys)
                app_ratio = app_img_n / (app_gen_n + 1e-12)

                losses.append(float(loss))
                app_img_norms.append(app_img_n)
                app_gen_norms.append(app_gen_n)
                app_ratios.append(app_ratio)
                raw_ratios.append(raw_ratio)

                for k in self.params:
                    vel[k] = self.momentum * vel[k] + applied_grads[k]
                    self.params[k] -= self.lr * vel[k]

            history.append(
                {
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "grad_norm_img": float(np.mean(app_img_norms)),
                    "grad_norm_gen": float(np.mean(app_gen_norms)),
                    "grad_norm_ratio": float(np.mean(app_ratios)),
                    "raw_grad_norm_ratio": float(np.mean(raw_ratios)),
                }
            )
        return history

    def predict_proba(self, X_img: np.ndarray, X_gen: np.ndarray) -> np.ndarray:
        logits, _, _ = self.forward_and_loss(X_img, X_gen, y=None)
        return sigmoid(logits.reshape(-1))


# ---------------------------------------------------------------------------
# Central Finite-Difference Analytical Gradient Verifier (< 1e-5)
# ---------------------------------------------------------------------------


def _finite_diff_check_model(
    model_name: str,
    params: dict[str, np.ndarray],
    loss_fn,
    analytical_grads: dict[str, np.ndarray],
    eps: float = 1e-6,
    max_checks_per_param: int = 24,
    seed: int = 123,
) -> dict[str, Any]:
    """Compare analytical gradients against central finite differences on sampled entries."""
    rng = np.random.default_rng(seed)
    per_param_errors: dict[str, float] = {}
    max_rel_error = 0.0

    for pname, arr in params.items():
        grad_a = analytical_grads[pname]
        flat = arr.reshape(-1)
        g_flat = grad_a.reshape(-1)
        n_elem = flat.size
        if n_elem <= max_checks_per_param:
            indices = np.arange(n_elem)
        else:
            indices = rng.choice(n_elem, size=max_checks_per_param, replace=False)

        p_max_err = 0.0
        for idx in indices:
            orig = float(flat[idx])
            flat[idx] = orig + eps
            loss_pos = float(loss_fn())
            flat[idx] = orig - eps
            loss_neg = float(loss_fn())
            flat[idx] = orig

            num_grad = (loss_pos - loss_neg) / (2.0 * eps)
            ana_grad = float(g_flat[idx])
            denom = max(1e-8, abs(num_grad) + abs(ana_grad))
            rel_err = abs(num_grad - ana_grad) / denom
            if rel_err > p_max_err:
                p_max_err = rel_err
        per_param_errors[pname] = float(p_max_err)
        if p_max_err > max_rel_error:
            max_rel_error = float(p_max_err)

    return {
        "model": model_name,
        "max_rel_error": float(max_rel_error),
        "passed": bool(max_rel_error < 1e-5),
        "per_param_max_rel_error": per_param_errors,
    }


def run_analytical_gradcheck(seed: int = 42, eps: float = 1e-6) -> dict[str, Any]:
    """Verify exact analytical gradients for all neural models including MMO nuclear-norm loss."""
    rng = np.random.default_rng(seed)
    B, d_img, d_gen = 16, 20, 12
    X_img = rng.normal(0.0, 1.0, size=(B, d_img))
    X_gen = rng.normal(0.0, 1.0, size=(B, d_gen))
    y = rng.integers(0, 2, size=B)
    w = rng.uniform(0.5, 2.0, size=B)

    results: list[dict[str, Any]] = []

    # 1. ImageOnlyNet
    m1 = ImageOnlyNet(d_img=d_img, hidden_dim=8, weight_decay=1e-2, seed=seed)
    _, _, c1 = m1.forward_and_loss(X_img, y, sample_weights=w)
    g1 = m1.backward(c1)
    results.append(
        _finite_diff_check_model(
            "ImageOnlyNet",
            m1.params,
            lambda: m1.forward_and_loss(X_img, y, sample_weights=w)[1],
            g1,
            eps=eps,
            seed=seed + 1,
        )
    )

    # 2. NaiveConcatFusion
    m2 = NaiveConcatFusion(d_img=d_img, d_gen=d_gen, h_img=8, h_gen=6, weight_decay=1e-2, seed=seed)
    _, _, c2 = m2.forward_and_loss(X_img, X_gen, y, sample_weights=w)
    g2 = m2.backward(c2)
    results.append(
        _finite_diff_check_model(
            "NaiveConcatFusion",
            m2.params,
            lambda: m2.forward_and_loss(X_img, X_gen, y, sample_weights=w)[1],
            g2,
            eps=eps,
            seed=seed + 2,
        )
    )

    # 3. AttentionGatedMMO (includes sigmoid gate + Braman MMO nuclear-norm SVD loss!)
    m3 = AttentionGatedMMO(
        d_img=d_img,
        d_gen=d_gen,
        hidden_dim=8,
        lambda_mmo=0.15,
        mmo_eps=1e-4,
        weight_decay=1e-2,
        seed=seed,
    )
    _, _, c3 = m3.forward_and_loss(X_img, X_gen, y, sample_weights=w)
    g3 = m3.backward(c3)
    results.append(
        _finite_diff_check_model(
            "AttentionGatedMMO",
            m3.params,
            lambda: m3.forward_and_loss(X_img, X_gen, y, sample_weights=w)[1],
            g3,
            eps=eps,
            seed=seed + 3,
        )
    )

    overall_max = max(r["max_rel_error"] for r in results)
    all_passed = all(r["passed"] for r in results)
    return {
        "threshold": 1e-5,
        "eps": eps,
        "overall_max_rel_error": float(overall_max),
        "all_passed": bool(all_passed),
        "models": results,
    }


if __name__ == "__main__":
    report = run_analytical_gradcheck()
    print(f"Gradcheck ALL PASSED: {report['all_passed']} (max_rel_error={report['overall_max_rel_error']:.3e})")
    for m in report["models"]:
        print(f"  {m['model']:20s}: max_rel_error={m['max_rel_error']:.3e} | passed={m['passed']}")
