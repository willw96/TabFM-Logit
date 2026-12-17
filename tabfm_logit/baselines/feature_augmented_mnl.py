"""
Feature-augmented multinomial logit (baseline).

    V_k(x) = V_k^struct(x) + alpha * log q_k(x)

All parameters, the structural coefficients and the scalar alpha, are fitted
jointly by maximum likelihood on the training rows, over the coefficients
themselves with their sign constraints as bounds (fit_bounded). That problem is
convex, so the fit is the global maximum, and a coefficient can end exactly at
zero. The multinomial logit's parameterization beta = -exp(theta) is not used for
the fit: log q already explains most of the choices here, theta can run far down,
and the optimizer then stops at a false zero because the gradient in theta
vanishes. Cost monotonicity holds by construction. The trade-off ratios are
computed from the jointly fitted structural coefficients, and they are undefined
where the cost coefficient is zero.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from tabfm_logit.baselines.mnl import (  # noqa: E402
    MAX_EPOCHS, MNL_SM, MNL_LPMC, MNL_IoT,
)


DATASET_MNL = {
    "swissmetro": (MNL_SM, 3), "swissmetro_resp": (MNL_SM, 3),
    "lpmc": (MNL_LPMC, 4), "lpmc_hh": (MNL_LPMC, 4),
    "iot_wearables": (MNL_IoT, 3),
}


class FeatureAugmentedMNL(nn.Module):
    """Multinomial logit with an additive alpha * log q_k term, fitted jointly."""

    def __init__(self, mnl_cls, n_alts: int):
        super().__init__()
        self.mnl = mnl_cls()
        self.n_alts = n_alts
        # alpha starts at 0, so training starts from the multinomial logit.
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def utilities(self, X, fm_probs):
        V = self.mnl.utilities(X)
        log_q = torch.log(fm_probs.clamp(min=1e-10))
        return V + self.alpha * log_q

    def forward(self, X, fm_probs):
        return torch.log_softmax(self.utilities(X, fm_probs), dim=1)

    def predict_proba(self, X, fm_probs):
        with torch.no_grad():
            return torch.exp(self.forward(X, fm_probs))

    def predict_proba_np(self, X_np, fm_probs_np):
        X = torch.tensor(X_np, dtype=torch.float32)
        q = torch.tensor(fm_probs_np, dtype=torch.float32)
        return self.predict_proba(X, q).numpy()

    def get_betas(self):
        b = self.mnl.get_betas()
        b["alpha"] = float(self.alpha.item())
        return b

    def get_trade_off_ratio(self):
        # From the jointly fitted structural coefficients.
        return self.mnl.get_trade_off_ratio()


def _design(model, X):
    """The utilities are linear in the coefficients, V = base + D b, with
    b = exp(theta) >= 0 for the sign-constrained ones (the sign is in D)."""
    P = dict(model.mnl.named_parameters())

    def V(on=None):
        with torch.no_grad():
            for k, p in P.items():
                p.fill_(-float("inf") if k.startswith("theta") else 0.0)
            if on is not None:
                P[on].fill_(0.0 if on.startswith("theta") else 1.0)
            return model.mnl.utilities(X).numpy()
    base = V()
    return base, np.stack([V(k) - base for k in P], axis=-1), list(P)


def fit_bounded(model, X, q, y, restarts=5):
    """Maximum likelihood over the coefficients with bounds (L-BFGS-B on scaled
    columns, restarted from its own solution). Returns the number of iterations
    and the largest entry of the projected gradient of the mean NLL (scaled)."""
    model.double()
    base, D, names = _design(model, torch.tensor(np.asarray(X), dtype=torch.float64))
    log_q = np.log(np.clip(np.asarray(q, dtype=float), 1e-10, None))
    D = np.concatenate([D, log_q[..., None]], axis=-1)
    scale = np.abs(D).max(axis=(0, 1))
    scale[scale == 0] = 1.0
    D, n, y = D / scale, np.arange(len(y)), np.asarray(y)
    signed = np.array([k.startswith("theta") for k in names] + [False])

    def nll(b):
        U = base + D @ b
        L = U - logsumexp(U, axis=1, keepdims=True)
        return -L[n, y].mean(), (np.einsum("nk,nkj->j", np.exp(L), D) - D[n, y].sum(0)) / len(y)

    b, it = np.zeros(D.shape[-1]), 0
    for _ in range(restarts):
        r = minimize(nll, b, jac=True, method="L-BFGS-B", bounds=[(0, None) if s else (None, None) for s in signed],
                     options={"maxiter": MAX_EPOCHS, "maxfun": 2 * MAX_EPOCHS, "ftol": 1e-15, "gtol": 1e-10, "maxcor": 50})
        b, it = r.x, it + int(r.nit)
    g = nll(b)[1]
    g = np.where(signed & (b == 0), np.minimum(g, 0), g)
    b = b / scale
    with torch.no_grad(), np.errstate(divide="ignore"):
        for k, p, v in zip(names, model.mnl.parameters(), b):
            p.fill_(float(np.log(v)) if k.startswith("theta") else float(v))   # log 0 = -inf: coefficient 0
        model.alpha.fill_(float(b[-1]))
    model.float()
    return it, float(np.abs(g).max())


def train_feature_aug(
    dataset_name: str,
    X_tr, y_tr, fm_tr,
    X_vl, y_vl, fm_vl,
    seed: int = 42,
    bootstrap: bool = True,
    verbose: bool = False,
) -> FeatureAugmentedMNL:
    """Joint maximum-likelihood fit of every parameter on the training rows
    (``fit_bounded``; the validation rows are used only for the verbose report).
    With ``bootstrap=True`` the training rows are resampled with replacement
    using ``seed``. How the fit ended is stored on the model (``fit_info``)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if bootstrap:
        rng = np.random.RandomState(seed)
        n = len(X_tr)
        idx = rng.choice(n, size=n, replace=True)
        X_tr = np.asarray(X_tr)[idx]
        y_tr = np.asarray(y_tr)[idx]
        fm_tr = np.asarray(fm_tr)[idx]

    mnl_cls, n_alts = DATASET_MNL[dataset_name]
    model = FeatureAugmentedMNL(mnl_cls, n_alts)

    it, g = fit_bounded(model, X_tr, fm_tr, y_tr)
    model.fit_info = {"method": "maximum likelihood with bounds, L-BFGS-B", "iterations": it, "max_abs_grad": g}

    if verbose:
        Xv = torch.tensor(X_vl, dtype=torch.float32)
        qv = torch.tensor(fm_vl, dtype=torch.float32)
        with torch.no_grad():
            preds = model.predict_proba(Xv, qv).argmax(dim=1).numpy()
        v_acc = float((preds == y_vl).mean())
        print(f"  feature-aug (maximum likelihood): {it} L-BFGS-B iterations, max |projected grad| {g:.1e}.  "
              f"val_acc={v_acc:.4f}  α={model.alpha.item():+.4f}")

    return model
