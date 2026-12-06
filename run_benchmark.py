"""Benchmark Cox models on simulated post-CAR-T cohorts.

For each measurement-noise level, simulate many independent cohorts, build
landmark features at day 90, and compare cross-validated C-index of three
models. Writes results.csv, summary.md and results.png into --out.

    python run_benchmark.py --n-cohorts 50 --n 300 --out results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ctdna_sandbox import (
    LOD,
    CoxPH,
    SimConfig,
    concordance_index,
    kaplan_meier,
    landmark_features,
    simulate_cohort,
)

MODELS = {
    "clinical only": ["clin"],
    "baseline ctDNA + clinical": ["baseline", "clin"],
    "kinetics + clinical": ["baseline", "slope", "undetectable", "clin"],
}
NOISE_LEVELS = [0.15, 0.3, 0.6]
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#6b6b6b"
MODEL_COLORS = {"clinical only": GREY, "baseline ctDNA + clinical": BLUE, "kinetics + clinical": ORANGE}


def stratified_folds(event: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Fold labels 0..k-1, balanced within event / non-event."""
    folds = np.empty(len(event), dtype=int)
    for cls in (0, 1):
        idx = rng.permutation(np.where(event == cls)[0])
        folds[idx] = np.arange(len(idx)) % k
    return folds


def cv_cindex(df: pd.DataFrame, cols: list[str], k: int, seed: int) -> float:
    """Mean out-of-fold C-index over k folds."""
    folds = stratified_folds(df["event"].to_numpy(), k, np.random.default_rng(seed))
    scores = []
    for f in range(k):
        train, test = df[folds != f], df[folds == f]
        model = CoxPH(l2=1e-3).fit(train[cols].to_numpy(), train["time"], train["event"])
        lp = model.predict_lp(test[cols].to_numpy())
        scores.append(concordance_index(test["time"], test["event"], lp))
    return float(np.nanmean(scores))


def run(n_cohorts: int, n: int, landmark: float, k: int, base_seed: int) -> pd.DataFrame:
    rows = []
    for noise in NOISE_LEVELS:
        for i in range(n_cohorts):
            seed = base_seed + i
            patients, meas = simulate_cohort(SimConfig(n=n, noise_sd=noise, seed=seed))
            df = landmark_features(patients, meas, landmark)
            if df["event"].sum() < 2 * k:
                continue
            for name, cols in MODELS.items():
                rows.append(
                    {
                        "noise_sd": noise,
                        "cohort_seed": seed,
                        "model": name,
                        "cindex": cv_cindex(df, cols, k, seed),
                        "n_at_risk": len(df),
                        "n_events": int(df["event"].sum()),
                        "frac_undetectable": float(df["undetectable"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    wide = res.pivot_table(index=["noise_sd", "cohort_seed"], columns="model", values="cindex")
    out = []
    for noise, g in wide.groupby(level="noise_sd"):
        for name in MODELS:
            row = {
                "noise_sd": noise,
                "model": name,
                "mean_cindex": g[name].mean(),
                "sd_across_cohorts": g[name].std(),
            }
            if name != "clinical only":
                d = g[name] - g["clinical only"]
                half = 1.96 * d.std() / np.sqrt(len(d))
                row.update(
                    paired_diff_vs_clinical=d.mean(), diff_ci_low=d.mean() - half, diff_ci_high=d.mean() + half
                )
            out.append(row)
    return pd.DataFrame(out)


def make_figure(res: pd.DataFrame, summ: pd.DataFrame, n: int, landmark: float, path: Path):
    cfg = SimConfig(n=n, noise_sd=0.3, seed=0)
    patients, meas = simulate_cohort(cfg)
    df = landmark_features(patients, meas, landmark)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # A: example trajectories
    ax = axes[0]
    rng = np.random.default_rng(0)
    for pid in rng.choice(patients["patient_id"], 40, replace=False):
        g = meas[meas["patient_id"] == pid]
        relapsed = patients.loc[pid, "event"] == 1
        ax.plot(g["day"], g["log10_vaf"], "-o", ms=2.5, lw=0.9, alpha=0.65,
                color=ORANGE if relapsed else BLUE)
    ax.axhline(LOD, color="k", ls="--", lw=0.8)
    ax.axvline(landmark, color=GREY, ls=":", lw=1)
    ax.text(landmark + 8, ax.get_ylim()[1] - 0.15, "landmark", color=GREY, fontsize=8, va="top")
    ax.text(740, LOD + 0.05, "assay LOD", fontsize=8, ha="right")
    ax.plot([], [], color=ORANGE, label="relapsed"); ax.plot([], [], color=BLUE, label="no relapse")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_xlabel("days since CAR-T"); ax.set_ylabel("log10 VAF (simulated)")
    ax.set_title("A  Simulated ctDNA trajectories (40 patients)", loc="left", fontsize=10)

    # B: Kaplan-Meier by undetectable at landmark
    ax = axes[1]
    for flag, label, color in [(1, "undetectable at day 90", BLUE), (0, "detectable at day 90", ORANGE)]:
        g = df[df["undetectable"] == flag]
        t, s = kaplan_meier(g["time"], g["event"])
        ax.step(np.append(t, df["time"].max()), np.append(s, s[-1]), where="post", color=color,
                lw=2, label=f"{label} (n={len(g)})")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("days since landmark (day 90)"); ax.set_ylabel("relapse-free probability")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("B  Kaplan-Meier, one simulated cohort", loc="left", fontsize=10)

    # C: C-index vs noise
    ax = axes[2]
    for name in MODELS:
        s = summ[summ["model"] == name]
        ax.errorbar(s["noise_sd"], s["mean_cindex"], yerr=s["sd_across_cohorts"], marker="o", capsize=3,
                    color=MODEL_COLORS[name], label=name, lw=1.6)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xticks(NOISE_LEVELS)
    ax.set_xlabel("measurement noise SD (log10 units)"); ax.set_ylabel("cross-validated C-index")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("C  Mean ± SD across simulated cohorts", loc="left", fontsize=10)

    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cohorts", type=int, default=50)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--landmark", type=float, default=90.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    res = run(args.n_cohorts, args.n, args.landmark, args.folds, args.seed)
    summ = summarize(res)
    res.to_csv(out / "results.csv", index=False)

    try:
        table = summ.round(3).to_markdown(index=False)
    except ImportError:
        table = summ.round(3).to_string(index=False)
    (out / "summary.md").write_text(table + "\n")
    print(table)

    desc = res.groupby("noise_sd")[["n_at_risk", "n_events", "frac_undetectable"]].mean().round(3)
    print("\nMean cohort characteristics at landmark:\n", desc)
    make_figure(res, summ, args.n, args.landmark, out / "results.png")


if __name__ == "__main__":
    main()
