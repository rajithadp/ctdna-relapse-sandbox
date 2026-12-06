# ctdna-relapse-sandbox

A small, tested sandbox for **relapse-risk modeling from longitudinal ctDNA**, built entirely on **simulated data**. It shows the modeling workflow (landmark analysis, Cox proportional hazards, cross-validated C-index, Kaplan-Meier) against a known ground truth, and how assay noise and the limit of detection affect it.

> **All data are synthetic.** Nothing here is calibrated to real patients, and no result should be read as clinical evidence. The point is to test methods, not to claim biology.

![results](results/results.png)

## What it does

1. **Simulate** a post-CAR-T cohort (`ctdna_sandbox/simulate.py`). Each patient has a latent baseline ctDNA level, a latent clearance speed and a clinical covariate. Relapse times follow a Weibull proportional-hazards model driven by these latents. The analyst only sees noisy ctDNA measurements, left-censored at an assay limit of detection (LOD), on a fixed schedule (day 0 to 730), with administrative censoring and random drop-out.
2. **Landmark analysis at day 90** (`features.py`). Only patients still under follow-up at day 90 are kept, features use measurements up to day 90 only, and time is re-zeroed at the landmark. A test checks that changing post-landmark measurements does not change the features.
3. **Cox PH model** (`cox.py`), implemented from scratch with numpy (Breslow ties, Newton-Raphson, optional ridge penalty).
4. **Metrics** (`metrics.py`): Harrell's C-index and Kaplan-Meier.
5. **Benchmark** (`run_benchmark.py`): 50 independent cohorts (n = 300) at each of three noise levels. For each cohort, 5-fold cross-validation (stratified by event) of three models:
   - clinical covariate only
   - baseline ctDNA + clinical
   - ctDNA kinetics (baseline, slope over the first 90 days, undetectable at day 90) + clinical

## Results (mean cross-validated C-index over 50 cohorts)

About 273 patients at risk and 92 relapses per cohort at the landmark; about 66 % are undetectable at day 90.

| Noise SD (log10) | Clinical only | + baseline ctDNA | + kinetics |
|---:|---:|---:|---:|
| 0.15 | 0.597 | 0.641 | 0.686 |
| 0.30 | 0.597 | 0.636 | 0.683 |
| 0.60 | 0.597 | 0.624 | 0.672 |

Paired difference vs clinical only at noise 0.30 (95 % CI across cohorts): baseline ctDNA +0.039 (0.032 to 0.047), kinetics +0.086 (0.076 to 0.096). Full table: `results/summary.md`; per-cohort scores: `results/results.csv`.

Reading it: kinetic features beat baseline level alone because the simulated hazard depends on clearance speed, and the benefit shrinks only modestly as measurement noise rises. The clinical-only score is identical across noise levels because the same cohort seeds (and hence the same patients and outcomes) are reused; only the ctDNA measurement noise changes.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                      # 9 tests
python run_benchmark.py --n-cohorts 50 --n 300 --out results
```

The full benchmark takes about 15 seconds.

## Tests

- Cox coefficients match an independent O(n^2) likelihood maximized with `scipy.optimize` (with and without tied event times).
- Cox recovers known coefficients on a large simulated sample.
- C-index and Kaplan-Meier match hand-computed examples, including censoring.
- Simulation is reproducible, respects the LOD and follow-up, and gives a plausible event rate.
- Landmark features contain no post-landmark information.

## Limitations (read before citing anything)

- **The model is correctly specified by construction.** Data are generated from a Cox model, so Cox is expected to do well. This validates the workflow, not the method's performance on real data, where proportional hazards, non-linearity and unmeasured confounding all apply.
- **Left-censored values are set to the LOD**, which biases slopes and nadirs for fast responders. A Tobit-style or joint longitudinal-survival model would handle this properly and is the obvious next step.
- **No molecular rebound before relapse, no time-varying covariates, no competing risks** (e.g. death without relapse), and a single landmark time.
- **No calibration assessment or external validation**, only discrimination (C-index) from internal cross-validation.
- **Own Cox implementation.** It was written because `lifelines` was not installable in the build environment. For real analyses use `lifelines`, `scikit-survival` or R's `survival` package.
- The effect sizes, noise levels and baseline hazard are arbitrary choices, not estimates from patient data.

## Ideas for extension

- Replace the LOD substitution with a left-censored (Tobit) longitudinal model.
- Add a rebound phase and time-varying ctDNA covariates.
- Compare against penalized Cox or random survival forests, and add calibration plots.
- Repeat with a real public longitudinal ctDNA dataset if one with relapse outcomes is available.
