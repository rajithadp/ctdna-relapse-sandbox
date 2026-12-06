"""Simulate a post-CAR-T cohort with longitudinal ctDNA and relapse outcomes.

ALL DATA PRODUCED HERE ARE SYNTHETIC. Nothing in this module is calibrated to
real patients; it exists so that modeling code can be tested against a known
ground truth.

Generative model (per patient)
------------------------------
Latent quantities:
    b     baseline ctDNA level, log10 VAF            ~ N(-1.5, 0.7)
    q     response quality (higher = faster clearance) ~ N(0, 1)
    clin  a standardized clinical covariate (LDH-like) ~ N(0, 1)

True ctDNA trajectory (log10 VAF) declines linearly in log space:
    log10 c(t) = b - s * t,   s = 0.02 * exp(0.5 * q)   [log10 units per day]

Relapse hazard (proportional hazards, Weibull baseline):
    h(t) = base_hazard * shape * t^(shape-1) * exp(lp)
    lp   = beta_burden * z_b - beta_clearance * q + beta_clin * clin
where z_b = (b + 1.5) / 0.7.  So relapse risk depends on the latent burden and
clearance speed, which the analyst only sees through noisy, left-censored
ctDNA measurements.

Observation process:
    observed = true + N(0, noise_sd), then left-censored at the assay limit of
    detection (LOD): anything below LOD is reported as LOD and flagged
    undetected. Measurements are taken on a fixed schedule and only while the
    patient is still under follow-up.

Censoring: administrative at ``followup_days`` plus exponential drop-out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOD = -3.0  # log10 VAF assay limit of detection (0.1 % VAF)
TRUE_FLOOR = -5.0  # true ctDNA cannot decline below this
SCHEDULE = np.array([0, 14, 28, 60, 90, 180, 270, 365, 545, 730], dtype=float)

BASELINE_MEAN = -1.5
BASELINE_SD = 0.7


@dataclass
class SimConfig:
    n: int = 300
    noise_sd: float = 0.3  # assay + biological noise on the log10 scale
    base_hazard: float = 0.0006  # relapse hazard per day at lp = 0 (shape 1)
    weibull_shape: float = 1.0
    beta_burden: float = 0.5  # log hazard ratio per SD of baseline ctDNA
    beta_clearance: float = 0.7  # log hazard ratio per SD of response quality
    beta_clin: float = 0.4  # log hazard ratio per SD of the clinical covariate
    followup_days: float = 730.0
    dropout_rate: float = 0.0002  # per day
    seed: int = 0


def simulate_cohort(cfg: SimConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(patients, measurements)``.

    patients: one row per patient with observed ``time`` (days from CAR-T
        infusion), ``event`` (1 = relapse), the observed covariate ``clin``,
        and ground-truth columns prefixed ``true_`` (for validation only; a
        real analysis never has these).
    measurements: long table with ``patient_id``, ``day``, ``log10_vaf``
        (left-censored at LOD) and ``detected``.
    """
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n

    b = rng.normal(BASELINE_MEAN, BASELINE_SD, n)
    q = rng.normal(0.0, 1.0, n)
    clin = rng.normal(0.0, 1.0, n)
    slope = 0.02 * np.exp(0.5 * q)

    z_b = (b - BASELINE_MEAN) / BASELINE_SD
    lp = cfg.beta_burden * z_b - cfg.beta_clearance * q + cfg.beta_clin * clin

    # Weibull relapse times via inverse transform: H(t) = base * exp(lp) * t^shape
    u = rng.uniform(size=n)
    t_relapse = (-np.log(u) / (cfg.base_hazard * np.exp(lp))) ** (1.0 / cfg.weibull_shape)
    t_dropout = rng.exponential(1.0 / cfg.dropout_rate, n)
    t_censor = np.minimum(t_dropout, cfg.followup_days)

    time = np.minimum(t_relapse, t_censor)
    event = (t_relapse <= t_censor).astype(int)

    patients = pd.DataFrame(
        {
            "patient_id": np.arange(n),
            "time": time,
            "event": event,
            "clin": clin,
            "true_baseline": b,
            "true_quality": q,
            "true_lp": lp,
        }
    )

    rows = []
    for i in range(n):
        days = SCHEDULE[SCHEDULE <= time[i]]
        true_log = np.maximum(b[i] - slope[i] * days, TRUE_FLOOR)
        obs = true_log + rng.normal(0.0, cfg.noise_sd, days.size)
        detected = obs >= LOD
        obs = np.where(detected, obs, LOD)
        rows.append(
            pd.DataFrame(
                {"patient_id": i, "day": days, "log10_vaf": obs, "detected": detected}
            )
        )
    measurements = pd.concat(rows, ignore_index=True)
    return patients, measurements
