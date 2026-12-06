"""Landmark feature extraction.

A landmark analysis predicts outcomes AFTER a fixed time point using only
information available AT OR BEFORE it. Patients who relapsed or were censored
before the landmark are excluded, and follow-up time is re-zeroed at the
landmark. This avoids immortal-time bias and information leakage from
measurements taken after the landmark.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["baseline", "slope", "nadir", "undetectable", "clin"]


def landmark_features(
    patients: pd.DataFrame, measurements: pd.DataFrame, landmark: float = 90.0
) -> pd.DataFrame:
    """Build one row per at-risk patient at ``landmark`` (days).

    Columns: baseline (day-0 log10 VAF), slope (OLS slope of log10 VAF per day
    over measurements up to the landmark), nadir (lowest observed value),
    undetectable (1 if the last measurement at or before the landmark is below
    the assay LOD), clin, plus ``time`` (days since landmark) and ``event``.

    Caveat: values below the LOD are stored AT the LOD, so slope and nadir are
    biased for fast responders. A Tobit-style or joint model would handle this
    properly; this sandbox deliberately keeps the simple version so the bias
    can be discussed.
    """
    at_risk = patients[patients["time"] > landmark]
    m = measurements[
        (measurements["day"] <= landmark)
        & measurements["patient_id"].isin(at_risk["patient_id"])
    ].sort_values(["patient_id", "day"])

    rows = []
    for pid, g in m.groupby("patient_id"):
        days = g["day"].to_numpy()
        vals = g["log10_vaf"].to_numpy()
        slope = np.polyfit(days, vals, 1)[0] if days.size >= 2 else np.nan
        rows.append(
            {
                "patient_id": pid,
                "baseline": vals[0],
                "slope": slope,
                "nadir": vals.min(),
                "undetectable": int(not g["detected"].iloc[-1]),
            }
        )
    feats = pd.DataFrame(rows)
    out = at_risk[["patient_id", "clin", "time", "event"]].merge(feats, on="patient_id")
    out["time"] = out["time"] - landmark
    return out.reset_index(drop=True)
