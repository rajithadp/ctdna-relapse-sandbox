"""Cox proportional hazards model, implemented from scratch with numpy.

Why not lifelines / scikit-survival? They were not available in the
environment this was built in. For real analyses use those libraries or R's
`survival`; this implementation is validated against an independent optimizer
in tests/test_cox.py.

Method: Breslow approximation for ties, Newton-Raphson with step halving, and
an optional L2 (ridge) penalty on the standardized coefficients.
"""

from __future__ import annotations

import numpy as np


def _partial_likelihood(beta, X, time, event, l2):
    """Penalized log partial likelihood, gradient and Hessian.

    X, time, event must be sorted by time ascending.
    """
    n, p = X.shape
    eta = X @ beta
    eta_max = eta.max()  # stabilizes exp()
    w = np.exp(eta - eta_max)

    # Risk-set sums: suffix sums over subjects with time >= t_i
    S0 = np.cumsum(w[::-1])[::-1]
    S1 = np.cumsum((w[:, None] * X)[::-1], axis=0)[::-1]
    S2 = np.cumsum((w[:, None, None] * X[:, :, None] * X[:, None, :])[::-1], axis=0)[::-1]

    # Breslow ties: every subject's risk set starts at the first index with the same time
    start = np.searchsorted(time, time, side="left")
    ev = event.astype(bool)
    k = start[ev]
    s0, s1, s2 = S0[k], S1[k], S2[k]

    ll = np.sum(eta[ev]) - np.sum(np.log(s0) + eta_max)
    xbar = s1 / s0[:, None]
    grad = np.sum(X[ev] - xbar, axis=0)
    hess = -np.sum(s2 / s0[:, None, None] - xbar[:, :, None] * xbar[:, None, :], axis=0)

    ll -= 0.5 * l2 * (beta @ beta)
    grad = grad - l2 * beta
    hess = hess - l2 * np.eye(p)
    return ll, grad, hess


class CoxPH:
    """Minimal Cox PH model.

    Parameters
    ----------
    l2 : ridge penalty on standardized coefficients (0 = unpenalized).
    """

    def __init__(self, l2: float = 1e-3, max_iter: int = 50, tol: float = 1e-8):
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, time, event):
        X = np.asarray(X, dtype=float)
        time = np.asarray(time, dtype=float)
        event = np.asarray(event, dtype=int)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        if event.sum() == 0:
            raise ValueError("No events: the Cox model is not identifiable")

        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        Z = (X - self.mean_) / self.scale_

        order = np.argsort(time, kind="stable")
        Z, t, e = Z[order], time[order], event[order]

        beta = np.zeros(Z.shape[1])
        ll, g, H = _partial_likelihood(beta, Z, t, e, self.l2)
        self.n_iter_ = 0
        for it in range(self.max_iter):
            step = np.linalg.solve(-H, g)  # ascent direction (H is negative definite)
            scale = 1.0
            while scale > 1e-6:
                new_ll, new_g, new_H = _partial_likelihood(beta + scale * step, Z, t, e, self.l2)
                if new_ll >= ll - 1e-12:
                    break
                scale /= 2.0
            beta = beta + scale * step
            converged = np.max(np.abs(scale * step)) < self.tol
            ll, g, H = new_ll, new_g, new_H
            self.n_iter_ = it + 1
            if converged:
                break

        self.coef_std_ = beta
        self.coef_ = beta / self.scale_  # log hazard ratio per original feature unit
        self.loglik_ = ll
        self._hessian_ = H
        return self

    def predict_lp(self, X):
        """Linear predictor (higher = higher relapse risk)."""
        X = np.asarray(X, dtype=float)
        return ((X - self.mean_) / self.scale_) @ self.coef_std_

    def standard_errors(self):
        """Approximate SEs of coef_ (original units) from the observed information."""
        cov_std = np.linalg.inv(-self._hessian_)
        return np.sqrt(np.diag(cov_std)) / self.scale_
