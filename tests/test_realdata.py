import numpy as np
import pandas as pd
from scipy.stats import CensoredData, logrank

from ctdna_sandbox.metrics import logrank_pvalue
from ctdna_sandbox.realdata import grouped_folds, landmark_table


def _samples():
    """Tiny frame with the real column names. Episode A is eligible, B progresses before
    the landmark, C has no post-baseline sample, D has no baseline sample."""
    def row(ep, pid, day, ppm, lod, det, pfs_days, pfs_event=1):
        return dict(episode=ep, patient_id=pid, days_from_baseline=day, PPM=ppm,
                    **{"LOD (PPM)": lod}, detected=det, pfs_days=pfs_days,
                    pfs_event=pfs_event, age=60, baseline_albumin=4.0, baseline_nl_ratio=3.0)
    rows = [
        row("A_1", "A", 0, 1000.0, 2.0, True, 100),
        row("A_1", "A", 21, 0.0, 2.0, False, 100),       # undetectable -> floored at LOD
        row("A_1", "A", 60, 5.0, 2.0, True, 100),         # after landmark: must be ignored
        row("B_1", "B", 0, 500.0, 2.0, True, 20),         # PFS 20 d <= landmark 28 -> excluded
        row("B_1", "B", 14, 100.0, 2.0, True, 20),
        row("C_1", "C", 0, 500.0, 2.0, True, 90),         # no later sample -> excluded
        row("D_1", "D", 21, 500.0, 2.0, True, 90),        # no baseline -> excluded
    ]
    return pd.DataFrame(rows)


def test_landmark_table_eligibility_and_features():
    t = landmark_table(_samples(), landmark=28.0)
    assert list(t["episode"]) == ["A_1"]
    r = t.iloc[0]
    assert r["time"] == 100 - 28
    assert np.isclose(r["ct_base"], np.log10(1000.0))
    assert np.isclose(r["ct_last"], np.log10(2.0))            # floored at LOD, not log10(0)
    assert np.isclose(r["ct_delta"], np.log10(2.0) - 3.0)
    assert r["undetectable_last"] == 1 and r["drop30"] == 1


def test_landmark_ignores_post_landmark_samples():
    s = _samples()
    s2 = s.copy()
    s2.loc[s2["days_from_baseline"] > 28, "PPM"] = 1e9
    cols = ["ct_base", "ct_last", "ct_delta", "undetectable_last", "drop30"]
    np.testing.assert_allclose(landmark_table(s, 28.0)[cols].values,
                               landmark_table(s2, 28.0)[cols].values)


def test_grouped_folds_keep_patients_together():
    groups = np.array(["a", "a", "b", "c", "c", "c", "d", "e", "e", "f"])
    folds = grouped_folds(groups, 3, np.random.default_rng(0))
    for g in np.unique(groups):
        assert len(set(folds[groups == g])) == 1
    assert len(set(folds)) == 3


def test_logrank_matches_scipy():
    rng = np.random.default_rng(5)
    t = rng.exponential(10, 120)
    e = (rng.uniform(size=120) < 0.8).astype(int)
    g = rng.integers(0, 2, 120)
    ref = logrank(CensoredData(uncensored=t[(e == 1) & (g == 0)], right=t[(e == 0) & (g == 0)]),
                  CensoredData(uncensored=t[(e == 1) & (g == 1)], right=t[(e == 0) & (g == 1)])).pvalue
    assert np.isclose(logrank_pvalue(t, e, g), ref, rtol=1e-6)
