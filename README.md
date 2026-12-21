# Survey weights and cluster validation in machine learning prediction

**Ghana DHS 2022 · Reproducibility package 1.0.0 · Samuel Ofori Boateng**

This software accompanies *Survey weights and cluster validation in machine learning prediction: a methodological evaluation in the 2022 Ghana Demographic and Health Survey*. It evaluates childhood anaemia and stunting using logistic regression, elastic net, random forest and XGBoost. The study compares survey weighting during fitting, cluster separation during validation and weighting during performance assessment.

## Start without survey data

From the extracted directory, run the following in Linux or Ubuntu under WSL. Use a fresh environment. The first command needs only the Python standard library.

```bash
python3 verify.py
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python smoke.py
```

The verifier checks file integrity, reconstructs 64 differences from 80 performance rows, recomputes 16 ratios of standard deviations and checks the sizes and metric ranges of four supplementary tables. These are arithmetic checks on published summaries. They cannot validate the original data extraction or recover bootstrap draws.

The smoke test creates temporary synthetic records in memory, exercises all four algorithms, tests frame alignment and leakage controls, runs a small recalibration simulation and checks one synthetic logistic regression refit. It deletes scratch outputs on exit. Allow several minutes. To keep a demonstration run, use `python code/paper01_pipeline.py smoke --out demo`. The synthetic generator is in `paper01_pipeline.synthetic()`. Small grids and short resampling runs are for software testing only. The release checks used Linux and Python 3.12.16. The original supplementary runs used Python 3.13.5 under WSL. Preserve file bytes and line endings for hash checks.

## What the estimates mean

The [OSF record](https://osf.io/p8uae/) was registered on 7 December 2026. The data were downloaded on 14 December. Version 1.1 clarified implementation on 15 December after descriptive checks. The 20 December post-analysis correction documented the date and improved formatting. Access to the record depends on its embargo.

| Comparison | Change | Other choices held constant |
|---|---|---|
| E8 − E6 | Weighted versus unweighted fitting | PSU-disjoint folds and weighted scoring |
| E4 − E8 | Individual versus PSU-disjoint validation | Weighted fitting and scoring |
| E8 − E7 | Weighted versus unweighted evaluation | Same predictions from weighted fitting with PSU-disjoint folds |
| C_cluster − C_individual | Inner splitting strategy | Common cluster-held-out outer folds |

PSU means primary sampling unit. The primary analysis scored tuning candidates with survey weights in both fitting arms. Higher AUROC and lower Brier score indicate better performance. The first three rows are the primary contrasts. The fourth is an additional comparison.

In `evidence/`, registered_primary_performance.csv and contrasts.csv supply point estimates and paired conditional intervals. The intervals hold predictions fixed over 2,000 stratified PSU draws. In refit_reconstructed_ratios.csv, ratio divides the refitted standard deviation by the fixed-prediction standard deviation across 100 matched replicates per model and outcome. The remaining four CSVs contain pooled supplementary performance only. No regional small-cell extracts are included.

## Reanalysis with independently authorised access

Request the 2022 Ghana DHS from [The DHS Program](https://dhsprogram.com/data/). Keep inputs and all derived files in an authorised private location outside this repository. Put exactly one GHPR8CFL.DTA and one GHKR8CFL.DTA in a ZIP, without nested ZIPs. Define ARCHIVE as its absolute path and WORK as a fresh private directory. Only use confirmation options when their conditions are met. Run without Python optimisation so assertions stay active.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python code/paper01_pipeline.py audit "$ARCHIVE" --out "$WORK/audit"
```

Review sample flow, missingness and fold feasibility. The study analysed 4,395 children for anaemia and 4,422 for stunting. Investigate discrepancies before modelling. After confirming the specification and applicable permissions, run the following computationally intensive steps.

```bash
python code/paper01_pipeline.py run "$ARCHIVE" --out "$WORK/main" --spec-confirmed
python code/advanced.py bootstrap --archive "$ARCHIVE" --out "$WORK/refits" --cache "$WORK/private" --workers 2 --replicates 100
python code/prepare_comparison.py "$WORK/main" "$WORK/refits"
python code/bootstrap_compare.py --archive "$ARCHIVE" --out "$WORK/refits" --selection-log "$WORK/refits/selection.csv" --primary "$WORK/main/performance.csv"
```

Inspect failures.csv and the job log before interpreting results. Use a new directory after a failed batch because the job scheduler skips previously logged jobs. The comparison requires agreement with the same run's primary results. The helper prepare_comparison.py is new to this release. It converts successful jobs to paired differences and extracts the selected folds. The package provides analysis scripts and selected aggregate outputs. It does not rebuild the typeset manuscript or every figure.

## Supplementary analyses and limitations

These analyses were added after registration. The four AMENDMENT files are preserved as working drafts for provenance. Their instructions and draft dates do not establish prospective registration. Run each script with --help for its accepted options. The smoke test runs both strict and supplementary implementations.

| Script under code/ | Purpose |
|---|---|
| run_phase8.py and run_phase8_supplementary.py | Strict and supplementary recalibration. A is unweighted fitting, B weighted fitting, C weighted intercept correction of A and D weighted intercept and slope correction of A. |
| run_phase1_5.py and run_factorial_supplementary.py | Strict and supplementary separation of fitting and tuning weights |
| run_missingness_nonresponse.py | Predictor missingness and outcome response sensitivity |
| run_geographical_validation.py | Geographical validation sensitivity |
| advanced.py | Bootstrap refits, expanded grids, learning curves and simulation |
| simulate_recalibration.py | Recalibration simulation. Use --out with a private output path. |

The V6.3–V6.6 runners enforce original archive or predecessor file hashes. A repackaged ZIP or regenerated file can differ byte for byte. These archival checks can block a fresh run even with authorised data. The primary pipeline reads the DTA members directly. Preserve all checks and report any failed comparison. For archival replication the order is recalibration, factorial, missingness, then geographical validation. The last two also require their own smoke and audit-only runs. Historical local checks passed, but only 60 of 64 registered baseline metrics matched within tolerance. The four discrepancies concerned unweighted logistic regression for stunting. Supplementary results use local paired baselines. They do not replace registered estimates.

The expanded-grid and learning-curve routines write private prediction caches. Never upload caches, model objects, raw data, predictions, logs or private working directories. This release contains no DHS person-level files. The test suite does not fit models on Ghana microdata.

## Citation and rights

Cite Samuel Ofori Boateng, *Survey weights and cluster validation in machine learning prediction: Ghana DHS 2022 reproducibility package*, version 1.0.0. Software is under the [MIT licence](LICENSE). Documentation and released aggregate tables are © 2026 Samuel Ofori Boateng and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These licences do not apply to DHS microdata or third-party dependencies.

## Release checks on 20 December 2026

| Synthetic run | Performance rows | Contrast or interval rows |
|---|---:|---:|
| Main experiment | 40 | 32 |
| Strict factorial | 16 | 40 |
| Strict recalibration | 16 | 48 |
| Supplementary recalibration | 16 | 48 |
| Supplementary factorial | 16 | 40 |
| Missingness and nonresponse | 40 | 104 |
| Geographical validation | 24 | 64 |

All seven individual smoke runs finished with zero failed tasks. The recalibration simulation produced 48 arm-level results across two replicates with no failed scenarios. The synthetic tests cover held-out outcome invariance, frame alignment, preprocessing isolation, region masking, response-weight bounds and other controls. The full Ghana experiment, expanded grid, learning curves and 800 production refits were not rerun for this packaging check.
