# ctdna-relapse-sandbox

A small, tested workflow for **progression/relapse-risk modeling from longitudinal ctDNA**, in two parts:

1. **Simulation** with a known ground truth, to test the method (post-CAR-T-style cohort, detection limit, censoring).
2. **Reanalysis of a real public cohort** (immunotherapy, tumor-informed ctDNA, 202 patients) using the same landmark + Cox workflow.

> **No new clinical claims.** Part 1 is synthetic. Part 2 reanalyzes someone else's public data for method practice. Neither is a clinical result.

## Part 1: simulated cohort

![simulation results](results/results.png)

Each simulated patient has a latent baseline ctDNA level, clearance speed and clinical covariate. Relapse follows a Weibull proportional-hazards model. The analyst sees only noisy ctDNA measurements, left-censored at a limit of detection (LOD), with administrative censoring and drop-out. A landmark at day 90 uses only earlier measurements.

Mean cross-validated C-index over 50 simulated cohorts (n = 300; about 273 at risk and 92 relapses per cohort at day 90):

| Noise SD (log10) | Clinical only | + baseline ctDNA | + kinetics |
|---:|---:|---:|---:|
| 0.15 | 0.597 | 0.641 | 0.686 |
| 0.30 | 0.597 | 0.636 | 0.683 |
| 0.60 | 0.597 | 0.624 | 0.672 |

The data are generated from a Cox model, so Cox is expected to do well. This part validates the workflow, not the method.

```bash
python run_benchmark.py --n-cohorts 50 --n 300 --out results
```

## Part 2: public real-data reanalysis

**Data:** Supplementary Table 2 (`SampleData` sheet) of Abbott et al., *Broad utility of ultrasensitive analysis of ctDNA dynamics across solid tumors treated with immunotherapy* (Personalis / VHIO). Open data, **CC BY 4.0**: <https://zenodo.org/records/13712749>. The file is **not included** in this repository; download `SupplementaryTable2(3).xlsx` from Zenodo and place it in `real_data/`. Please credit the original authors if you reuse anything.

![real-data results](real_data/results/real_data_results.png)

**What the table looks like** (checked on the file): 1,455 plasma samples from 202 patients with metastatic solid tumors treated with immunotherapy; tumor-informed ctDNA in parts per million (PPM) with a per-sample LOD; undetectable samples are stored as 0 PPM; PFS and OS per treatment episode.

**Choices that matter:**

- **Analysis unit = treatment episode.** 20 patients have a second and 2 a third treatment line with their own PFS, so there are 224 episodes. All cross-validation folds and bootstrap resamples are drawn **by patient**, so one patient never appears on both sides of a split.
- **Landmark at day 28**, matching the pre-cycle-2 sample (median day 21). Only samples taken up to the landmark and baseline covariates are used; episodes that progressed before day 28, lack a baseline sample, or have no later sample by day 28 are excluded. A unit test checks that changing later samples changes nothing.
- **Values below the LOD** are set to the sample's LOD before taking log10 (PPM = 0 would be undefined).
- **Clinical covariates:** age, albumin and log neutrophil-to-lymphocyte ratio. LDH (90 values "Unknown") and ECOG (13 missing, only 0 and 1) were left out.
- **Never used as features:** DCB, best RECIST response, beyond-progression flags and any PFS/OS column.
- **"30 % drop":** PPM at the last sample before the landmark is at most 70 % of baseline (my definition, not necessarily the paper's).

**Results at the day-28 landmark:** 175 episodes from 159 patients with 165 progressions; 28.6 % had a drop of at least 30 %.

| Model | Cross-validated C-index (patient-grouped, 20 repeats of 5-fold) |
|---|---:|
| Clinical only (age, albumin, log NLR) | 0.483 |
| + baseline ctDNA | 0.576 |
| + ctDNA kinetics (baseline, change, undetectable) | 0.601 |

- Gain over clinical only, patient bootstrap with out-of-bag scoring (300 resamples, mean and 95 % interval): baseline ctDNA **+0.081 (+0.013 to +0.154)**; kinetics **+0.109 (+0.031 to +0.196)**.
- No 30 % drop vs a drop: log-rank p = 1.7e-05; adjusted hazard ratio for no drop **2.18 (95 % CI 1.51 to 3.14)**, adjusted for age, albumin and log NLR. The CI treats episodes as independent, so it is somewhat optimistic.
- Same direction and similar size as the paper's own finding that patients without an early ctDNA decrease progress sooner, as I read it. The definitions and cohort splits differ, so the numbers are not expected to match exactly.
- Landmarks at days 21 and 35 give kinetics C-indices of 0.595 and 0.612 (`real_data/results/landmark_sensitivity.csv`).

**Reading it honestly:** the clinical covariates I chose carry essentially no signal here (0.48 is chance level), so the gain over them is a gain over nothing. Absolute discrimination from ctDNA is modest (about 0.58 to 0.60). Median PFS in this cohort is about two months and almost every episode progresses, so the data say little about long-term relapse.

```bash
python run_real_data.py --data real_data/SupplementaryTable2.xlsx --out real_data/results
```

## Layout

```
ctdna_sandbox/   simulate.py  features.py  cox.py  metrics.py  realdata.py
tests/           13 tests
run_benchmark.py     simulation benchmark
run_real_data.py     public-cohort analysis
```

Cox model: written from scratch with numpy (Breslow ties, Newton-Raphson, optional ridge). `lifelines` was not available when I built it, so it is validated against an independent optimizer in the tests. For real analyses use `lifelines`, `scikit-survival` or R's `survival`.

```bash
pip install -r requirements.txt
python -m pytest -q
```

## Tests (13)

- Cox coefficients match an independent likelihood maximized with `scipy.optimize`, with and without tied times; known coefficients are recovered.
- C-index, Kaplan-Meier and the log-rank p-value match hand examples and `scipy.stats.logrank`.
- Simulation is reproducible and respects the LOD and follow-up.
- Landmark features contain no post-landmark information, in both the simulation and the real-data builder.
- Patient-grouped folds never split a patient.

## Limitations

- **Simulation:** correctly specified by construction; no rebound phase, time-varying covariates, competing risks or calibration check.
- **Real data:** retrospective, heterogeneous tumor types and drugs, very early progression, no external validation, no calibration assessment, and a single analysis by me with choices made after seeing the table's structure (landmark, features). Treat the numbers as a worked example.
- **Detection limit:** substituting the LOD biases changes for fast responders. A Tobit-style or joint longitudinal-survival model is the proper next step. Two episodes whose baseline sat just above the LOD are counted as a 30 % drop although the floored change is about zero.
- **Own Cox implementation:** see above.

## Ideas for extension

- Replace LOD substitution with a left-censored model.
- Add a time-varying or joint model and a calibration plot.
- Add robust (patient-clustered) standard errors for the hazard ratios.
- Try the same workflow on a CAR-T low-pass WGS cohort once suitable data are available.
