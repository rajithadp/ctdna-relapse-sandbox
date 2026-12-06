"""Survival metrics: Harrell's C-index and the Kaplan-Meier estimator."""

from __future__ import annotations

import numpy as np


def concordance_index(time, event, risk) -> float:
    """Harrell's C-index. Higher ``risk`` should mean earlier events.

    A pair (i, j) is comparable if i had an event and t_i < t_j. It is
    concordant if risk_i > risk_j; tied risks count as 0.5.
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    risk = np.asarray(risk, dtype=float)

    comparable = event[:, None] & (time[:, None] < time[None, :])
    n_comp = comparable.sum()
    if n_comp == 0:
        return float("nan")
    concordant = comparable & (risk[:, None] > risk[None, :])
    tied = comparable & (risk[:, None] == risk[None, :])
    return float((concordant.sum() + 0.5 * tied.sum()) / n_comp)


def kaplan_meier(time, event):
    """Kaplan-Meier survival curve. Returns (times, survival) as step-function points,
    starting at (0, 1)."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    order = np.argsort(time, kind="stable")
    time, event = time[order], event[order]

    times, surv = [0.0], [1.0]
    s = 1.0
    for t in np.unique(time[event == 1]):
        at_risk = np.sum(time >= t)
        d = np.sum((time == t) & (event == 1))
        s *= 1.0 - d / at_risk
        times.append(float(t))
        surv.append(s)
    return np.array(times), np.array(surv)
