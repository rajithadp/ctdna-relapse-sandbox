import numpy as np
from scipy.optimize import minimize

from ctdna_sandbox import CoxPH, concordance_index, kaplan_meier


def _naive_neg_loglik(beta, X, time, event):
    """Independent O(n^2) Breslow partial likelihood, written differently from the model."""
    eta = X @ beta
    total = 0.0
    for i in np.where(event == 1)[0]:
        at_risk = time >= time[i]
        total += eta[i] - np.log(np.sum(np.exp(eta[at_risk])))
    return -total


def _make_data(n, beta, seed, rounding=None):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(beta)))
    t_event = rng.exponential(1.0 / np.exp(X @ beta))
    t_cens = rng.exponential(2.0, n)
    time = np.minimum(t_event, t_cens)
    if rounding is not None:  # creates tied event times
        time = np.round(time, rounding)
        time[time == 0] = 10.0 ** (-rounding)
    event = (t_event <= t_cens).astype(int)
    return X, time, event


def test_cox_matches_independent_optimizer():
    X, time, event = _make_data(150, np.array([0.7, -0.4, 0.0]), seed=1)
    model = CoxPH(l2=0.0).fit(X, time, event)
    ref = minimize(_naive_neg_loglik, np.zeros(3), args=(X, time, event), method="BFGS")
    np.testing.assert_allclose(model.coef_, ref.x, atol=1e-3)


def test_cox_matches_optimizer_with_tied_times():
    X, time, event = _make_data(150, np.array([0.5, -0.5]), seed=2, rounding=1)
    assert len(np.unique(time)) < len(time)  # ties really present
    model = CoxPH(l2=0.0).fit(X, time, event)
    ref = minimize(_naive_neg_loglik, np.zeros(2), args=(X, time, event), method="BFGS")
    np.testing.assert_allclose(model.coef_, ref.x, atol=1e-3)


def test_cox_recovers_known_coefficients():
    true = np.array([0.8, -0.5])
    X, time, event = _make_data(5000, true, seed=3)
    model = CoxPH(l2=0.0).fit(X, time, event)
    np.testing.assert_allclose(model.coef_, true, atol=0.1)
    # estimates should sit within ~4 standard errors of the truth
    z = np.abs(model.coef_ - true) / model.standard_errors()
    assert np.all(z < 4)


def test_cindex_known_values():
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1, 1, 1, 1])
    assert concordance_index(time, event, risk=np.array([4, 3, 2, 1])) == 1.0
    assert concordance_index(time, event, risk=np.array([1, 2, 3, 4])) == 0.0
    assert concordance_index(time, event, risk=np.zeros(4)) == 0.5

    # Censoring: subject 0 is censored at t=1, so it is the earlier member of NO pair.
    event_c = np.array([0, 1, 1, 1])
    # comparable pairs: (1,2),(1,3),(2,3) -> 3 pairs; risk ranks all three correctly
    assert concordance_index(time, event_c, risk=np.array([0, 3, 2, 1])) == 1.0


def test_kaplan_meier_hand_example():
    # times 1,2,3 events; 4 censored. S(1)=3/4, S(2)=3/4*2/3=1/2, S(3)=1/2*1/2=1/4
    t, s = kaplan_meier([1, 2, 3, 4], [1, 1, 1, 0])
    np.testing.assert_allclose(t, [0, 1, 2, 3])
    np.testing.assert_allclose(s, [1.0, 0.75, 0.5, 0.25])
