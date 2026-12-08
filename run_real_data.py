"""Landmark Cox analysis of the PUBLIC Personalis/VHIO immunotherapy ctDNA cohort.

Data: Abbott et al., Supplementary Table 2 (CC BY 4.0), https://zenodo.org/records/13712749
Download `SupplementaryTable2(3).xlsx` yourself and pass its path:

    python run_real_data.py --data real_data/SupplementaryTable2.xlsx --out real_data/results

This is a REANALYSIS for method practice, not a new clinical result. Treatment episodes
(not patients) are the analysis unit; all folds and bootstrap resamples are drawn by patient.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ctdna_sandbox import CoxPH, concordance_index, kaplan_meier
from ctdna_sandbox.metrics import logrank_pvalue
from ctdna_sandbox.realdata import (
    CLINICAL,
    CTDNA_BASE,
    CTDNA_KINETICS,
    grouped_folds,
    landmark_table,
    load_public_cohort,
)

MODELS = {
    "clinical only": CLINICAL,
    "clinical + baseline ctDNA": CLINICAL + CTDNA_BASE,
    "clinical + ctDNA kinetics": CLINICAL + CTDNA_KINETICS,
}
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#6b6b6b"
COLORS = {"clinical only": GREY, "clinical + baseline ctDNA": BLUE, "clinical + ctDNA kinetics": ORANGE}


def fit_score(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> float:
    m = CoxPH(l2=1e-3).fit(train[cols].to_numpy(), train["time"], train["event"])
    return concordance_index(test["time"], test["event"], m.predict_lp(test[cols].to_numpy()))


def repeated_grouped_cv(df: pd.DataFrame, k: int, repeats: int, seed: int) -> pd.DataFrame:
    rows = []
    groups = df["patient_id"].to_numpy()
    for r in range(repeats):
        folds = grouped_folds(groups, k, np.random.default_rng(seed + r))
        for name, cols in MODELS.items():
            scores = [fit_score(df[folds != f], df[folds == f], cols) for f in range(k)]
            rows.append({"repeat": r, "model": name, "cindex": float(np.nanmean(scores))})
    return pd.DataFrame(rows)


def patient_bootstrap_oob(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Fit on a patient-level bootstrap sample, score on patients never drawn (out-of-bag)."""
    rng = np.random.default_rng(seed)
    pats = df["patient_id"].unique()
    by_pat = {p: df[df["patient_id"] == p] for p in pats}
    rows = []
    for b in range(n_boot):
        drawn = rng.choice(pats, size=len(pats), replace=True)
        oob = np.setdiff1d(pats, drawn)
        train = pd.concat([by_pat[p] for p in drawn])
        test = pd.concat([by_pat[p] for p in oob])
        if train["event"].sum() < 10 or test["event"].sum() < 10:
            continue
        scores = {name: fit_score(train, test, cols) for name, cols in MODELS.items()}
        rows.append({"boot": b, **scores})
    return pd.DataFrame(rows)


def hazard_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = MODELS["clinical + ctDNA kinetics"]
    m = CoxPH(l2=0.0).fit(df[cols].to_numpy(), df["time"], df["event"])
    se = m.standard_errors()
    sd = df[cols].std().to_numpy()
    out = pd.DataFrame({
        "feature": cols,
        "HR per unit": np.exp(m.coef_),
        "95% CI low": np.exp(m.coef_ - 1.96 * se),
        "95% CI high": np.exp(m.coef_ + 1.96 * se),
        "HR per SD": np.exp(m.coef_ * sd),
    })
    return out


def make_figure(df: pd.DataFrame, cv: pd.DataFrame, boot: pd.DataFrame, landmark: float, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    for _, r in df.iterrows():
        ax.plot([0, r["last_day"]], [r["ct_base"], r["ct_last"]], lw=0.7, alpha=0.45,
                color=BLUE if r["drop30"] else ORANGE)
    ax.plot([], [], color=BLUE, label=">=30 % drop")
    ax.plot([], [], color=ORANGE, label="no 30 % drop")
    ax.set_ylim(0, 6.9)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    ax.set_xlabel("days since baseline"); ax.set_ylabel("log10 PPM (floored at LOD)")
    ax.set_title("A  Baseline to last sample before landmark", loc="left", fontsize=10)

    ax = axes[1]
    for flag, label, color in [(1, ">=30 % drop", BLUE), (0, "no 30 % drop", ORANGE)]:
        g = df[df["drop30"] == flag]
        t, s = kaplan_meier(g["time"], g["event"])
        ax.step(np.append(t, df["time"].max()), np.append(s, s[-1]), where="post", color=color, lw=2,
                label=f"{label} (n={len(g)}, events={int(g['event'].sum())})")
    p = logrank_pvalue(df["time"], df["event"], 1 - df["drop30"])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(f"days since landmark (day {landmark:g})"); ax.set_ylabel("progression-free probability")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(0.97, 0.80, f"log-rank p = {p:.1e}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.set_title("B  Kaplan-Meier by early ctDNA response", loc="left", fontsize=10)

    ax = axes[2]
    for i, name in enumerate(["clinical + baseline ctDNA", "clinical + ctDNA kinetics"]):
        d = boot[name] - boot["clinical only"]
        lo, hi = np.percentile(d, [2.5, 97.5])
        ax.errorbar(i, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], marker="o", capsize=4,
                    color=COLORS[name], lw=1.8)
    ax.axhline(0, color="k", ls=":", lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["+ baseline\nctDNA", "+ ctDNA\nkinetics"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("gain in C-index over clinical only")
    ax.set_title("C  Patient bootstrap, mean and 95 % interval", loc="left", fontsize=10)

    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def run_one_landmark(samples: pd.DataFrame, landmark: float, args) -> dict:
    df = landmark_table(samples, landmark)
    cv = repeated_grouped_cv(df, args.folds, args.repeats, args.seed)
    boot = patient_bootstrap_oob(df, args.n_boot, args.seed)
    cv_mean = cv.groupby("model")["cindex"].mean()
    res = {"landmark": landmark, "episodes": len(df), "patients": df["patient_id"].nunique(),
           "events": int(df["event"].sum()), "frac_drop30": df["drop30"].mean()}
    for name in MODELS:
        res[f"cv_{name}"] = cv_mean[name]
    for name in ["clinical + baseline ctDNA", "clinical + ctDNA kinetics"]:
        d = boot[name] - boot["clinical only"]
        res[f"gain_{name}"] = d.mean()
        res[f"gain_{name}_lo"], res[f"gain_{name}_hi"] = np.percentile(d, [2.5, 97.5])
    res["n_boot_used"] = len(boot)
    return res, df, cv, boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="real_data/results")
    ap.add_argument("--landmark", type=float, default=28.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    samples = load_public_cohort(args.data)

    main_res, df, cv, boot = run_one_landmark(samples, args.landmark, args)
    sens = [main_res] + [run_one_landmark(samples, L, args)[0] for L in (21.0, 35.0)]
    sens_df = pd.DataFrame(sens).sort_values("landmark")
    sens_df.to_csv(out / "landmark_sensitivity.csv", index=False)

    hr = hazard_table(df)
    hr.to_csv(out / "hazard_ratios.csv", index=False)
    cv.to_csv(out / "cv_scores.csv", index=False)

    p = logrank_pvalue(df["time"], df["event"], 1 - df["drop30"])
    drop_cox = CoxPH(l2=0.0).fit(df[CLINICAL + ["drop30"]].to_numpy(), df["time"], df["event"])
    i = len(CLINICAL)
    hr_nodrop = float(np.exp(-drop_cox.coef_[i]))
    se = drop_cox.standard_errors()[i]
    ci = (float(np.exp(-drop_cox.coef_[i] - 1.96 * se)), float(np.exp(-drop_cox.coef_[i] + 1.96 * se)))

    lines = [f"Landmark day {args.landmark:g}: {main_res['episodes']} episodes, {main_res['patients']} patients, "
             f"{main_res['events']} progressions; {main_res['frac_drop30']:.1%} had a >=30 % drop.",
             f"Log-rank p (drop vs no drop): {p:.2e}; adjusted HR for NO 30 % drop (age, albumin, log NLR): "
             f"{hr_nodrop:.2f} (95 % CI {ci[0]:.2f} to {ci[1]:.2f})", "",
             "Repeated patient-grouped CV C-index (mean over repeats):"]
    for name in MODELS:
        lines.append(f"  {name}: {main_res['cv_' + name]:.3f}")
    lines += ["", "Gain over clinical only, patient-bootstrap OOB (mean, 95 % interval):"]
    for name in ["clinical + baseline ctDNA", "clinical + ctDNA kinetics"]:
        lines.append(f"  {name}: {main_res['gain_' + name]:+.3f} "
                     f"({main_res['gain_' + name + '_lo']:+.3f} to {main_res['gain_' + name + '_hi']:+.3f})")
    lines += ["", "Hazard ratios, kinetics model (unpenalized, all episodes):", hr.round(3).to_string(index=False),
              "", "Landmark sensitivity:", sens_df.round(3).to_string(index=False)]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    make_figure(df, cv, boot, args.landmark, out / "real_data_results.png")


if __name__ == "__main__":
    main()
