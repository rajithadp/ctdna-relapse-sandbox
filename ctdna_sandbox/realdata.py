"""Loader and landmark builder for the PUBLIC Personalis/VHIO immunotherapy ctDNA cohort.

Data: Abbott et al., "Broad utility of ultrasensitive analysis of ctDNA dynamics
across solid tumors treated with immunotherapy" (Supplementary Table 2, sheet
``SampleData``), CC BY 4.0, https://zenodo.org/records/13712749

Facts about the table that shape the analysis (checked on the file):

* One row per plasma sample (1,455 rows, 202 patients).
* The analysis unit is the *treatment episode*: ``baseline`` is the treatment-line
  index (1, 2, 3), and PFS/OS are constant within (patient_id, baseline) but differ
  between episodes of the same patient (224 episodes). Cross-validation must keep all
  episodes of a patient together.
* ``days_from_baseline`` is measured from the baseline sample of the episode.
* Undetectable samples have ``PPM == 0`` and ``detected == False``; ``LOD (PPM)`` is
  per sample. Values must be floored at the LOD before taking logs.
* ``DCB``, ``best_recist``, ``beyond_pd`` and the PFS/OS columns are outcomes or
  post-baseline information and are never used as features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CLINICAL = ["age", "albumin", "log_nlr"]
CTDNA_BASE = ["ct_base"]
CTDNA_KINETICS = ["ct_base", "ct_delta", "undetectable_last"]


def load_public_cohort(path: str) -> pd.DataFrame:
    """Read the ``SampleData`` sheet and add an ``episode`` id."""
    s = pd.read_excel(path, sheet_name="SampleData")
    s["episode"] = s["patient_id"].astype(str) + "_" + s["baseline"].astype(str)
    return s


def _log10_floored(ppm: pd.Series, lod: pd.Series) -> pd.Series:
    return np.log10(np.maximum(ppm.to_numpy(float), lod.to_numpy(float)))


def landmark_table(samples: pd.DataFrame, landmark: float = 28.0) -> pd.DataFrame:
    """One row per treatment episode that is still progression-free at ``landmark`` days.

    Uses only samples taken at or before the landmark, plus baseline covariates.
    Episodes need a baseline sample (day 0) and at least one later sample at or
    before the landmark. ``time`` is PFS in days measured from the landmark.

    Features
    --------
    age, albumin, log_nlr : baseline clinical covariates
    ct_base : log10 PPM at baseline, floored at the sample's LOD
    ct_last : log10 PPM of the latest sample at or before the landmark (floored)
    ct_delta : ct_last - ct_base (negative = decline), log10 units
    undetectable_last : 1 if the latest sample is below the LOD
    drop30 : 1 if PPM fell by at least 30 % from baseline (undetectable counts)
    """
    s = samples[samples["days_from_baseline"] <= landmark]
    outcomes = (
        samples.drop_duplicates("episode")
        .set_index("episode")[["patient_id", "pfs_days", "pfs_event", "age",
                               "baseline_albumin", "baseline_nl_ratio"]]
    )
    outcomes = outcomes[outcomes["pfs_days"] > landmark]

    rows = []
    for ep, g in s.groupby("episode"):
        if ep not in outcomes.index:
            continue
        base = g[g["days_from_baseline"] == 0]
        later = g[g["days_from_baseline"] > 0]
        if base.empty or later.empty:
            continue
        b = base.iloc[0]
        last = later.sort_values("days_from_baseline").iloc[-1]
        ct_base = _log10_floored(pd.Series([b["PPM"]]), pd.Series([b["LOD (PPM)"]]))[0]
        ct_last = _log10_floored(pd.Series([last["PPM"]]), pd.Series([last["LOD (PPM)"]]))[0]
        rows.append(
            {
                "episode": ep,
                "ct_base": ct_base,
                "ct_last": ct_last,
                "ct_delta": ct_last - ct_base,
                "undetectable_last": int(not last["detected"]),
                "drop30": int(last["PPM"] <= 0.7 * b["PPM"]),
                "last_day": float(last["days_from_baseline"]),
            }
        )
    feats = pd.DataFrame(rows).set_index("episode")
    out = outcomes.join(feats, how="inner")
    out["time"] = out["pfs_days"] - landmark
    out["event"] = out["pfs_event"].astype(int)
    out["albumin"] = out["baseline_albumin"].astype(float)
    out["log_nlr"] = np.log(out["baseline_nl_ratio"].astype(float))
    out["age"] = out["age"].astype(float)
    cols = ["patient_id", "time", "event", *CLINICAL, "ct_base", "ct_last", "ct_delta",
            "undetectable_last", "drop30", "last_day"]
    return out[cols].reset_index()


def grouped_folds(groups: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Fold label per row; all rows of one group (patient) share a fold."""
    uniq = rng.permutation(np.unique(groups))
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    return np.array([fold_of[g] for g in groups])
