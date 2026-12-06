import numpy as np

from ctdna_sandbox import LOD, SimConfig, landmark_features, simulate_cohort


def test_simulation_is_reproducible():
    a_p, a_m = simulate_cohort(SimConfig(n=50, seed=7))
    b_p, b_m = simulate_cohort(SimConfig(n=50, seed=7))
    assert a_p.equals(b_p) and a_m.equals(b_m)


def test_measurements_respect_lod_and_followup():
    p, m = simulate_cohort(SimConfig(n=200, seed=1))
    assert (m["log10_vaf"] >= LOD).all()
    assert ((m["log10_vaf"] == LOD) == (~m["detected"])).all()
    last_day = m.groupby("patient_id")["day"].max()
    assert (last_day.values <= p.set_index("patient_id").loc[last_day.index, "time"].values).all()


def test_event_rate_is_plausible():
    p, _ = simulate_cohort(SimConfig(n=2000, seed=2))
    assert 0.25 < p["event"].mean() < 0.65


def test_landmark_has_no_leakage():
    cfg = SimConfig(n=300, seed=3)
    p, m = simulate_cohort(cfg)
    f = landmark_features(p, m, landmark=90.0)
    # everyone in the landmark set was still under follow-up past the landmark
    orig = p.set_index("patient_id").loc[f["patient_id"]]
    assert (orig["time"].values > 90.0).all()
    # time is re-zeroed at the landmark
    np.testing.assert_allclose(f["time"].values, orig["time"].values - 90.0)
    # changing any post-landmark measurement must not change the features
    m2 = m.copy()
    m2.loc[m2["day"] > 90, "log10_vaf"] = 123.0
    f2 = landmark_features(p, m2, landmark=90.0)
    cols = ["baseline", "slope", "nadir", "undetectable"]
    np.testing.assert_allclose(f[cols].values, f2[cols].values)
