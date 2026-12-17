# Interoceptive training for anxiety in autistic adults: one-year follow-up and computational analysis

Code and data for Suksasilp et al. (in preparation). The computational model is a Bayesian inference model of the heartbeat discrimination task (HDT), fitted to trial-by-trial responses from the six training sessions of the interoceptive training group (n = 54). The statistical analyses are in two R Markdown notebooks.

## Contents

```
analysis_main.Rmd            analyses and figures in the order of the Results section
analysis_supplementary.Rmd   Supplementary Results (Appendix B), in the order of its sections
R/functions.R                data loading and helpers shared by the notebooks
code/                        MATLAB: model, fitting, model comparison, predictive checks, identifiability, recovery
fast/                        MATLAB: fast batched solver used to produce the reported results (see below)
tests/                       MATLAB: SPM solver vs batched solver, and regression against the reported fits
data/training/               trial-by-trial HDT training data, one file per participant
data/AD_training_trial_by_trial.xlsx   trial-by-trial confidence ratings
results/                     model fits (.out.mat) and the CSV files read by the notebooks
```

## Requirements

- MATLAB (tested on R2022b) with SPM12 (`spm12` and `spm12/toolbox/DEM` on the path). The Parallel Computing Toolbox is used when available.
- R (tested on 4.3.1) with dplyr, tidyr, readr, haven, readxl, lme4, lmerTest, emmeans, performance, ggplot2, ggrain, ggpp, GGally, effects.

## Computational modelling

`code/run_pipeline.m` runs every step in order:

1. `fit_models.m`: fits the 12 models (Table 2) to every participant by variational Laplace.
2. `compare_models.m`: random-effects Bayesian model selection at model and family level (Table 3, Supplementary Table B13).
3. `collect_model_outputs.m`: posterior means, derived precisions and trial-wise beliefs as CSV files for the notebooks.
4. `run_prior_predictive.m` / `prior_predictive.m`: prior predictive checks (Supplementary Tables B14, B15).
5. `identifiability.m`: simulates data from Model 11 at each participant's estimates and fits all 12 models to them.
6. `parameter_recovery.m`: correlations, bias and error of the re-estimated parameters (Supplementary Table B18), for Model 11 and Model 9.

The generative model is in `HDT_model.m`, its inversion in `HDT_invert.m`, and belief updating and learning in `spm_MDP_VB_X_HDT.m`, a modified version of SPM12's `spm_MDP_VB_X.m` (its header lists the changes).

### SPM solver and batched solver

The reported results were produced with the batched solver in `fast/`. `hdt_solve_batch.m` is a vectorised version of `spm_MDP_VB_X_HDT.m` for these models, `hdt_mdp_L_batch.m` gets the log-likelihood of many parameter vectors in one call, and `spm_nlsi_Newton_batch.m` is SPM12's `spm_nlsi_Newton.m` with the finite-difference evaluations batched. The forward model gives the same output as the SPM routine, and fits agree to within 10^-3 (posterior means and free energy) while taking much less runtime.

The SPM implementation is included and used by default (`fast = 0` in each function), for consistency with other work using these routines. `tests/test_equivalence.m` compares the two on four participants (forward model, fitting, simulation, identifiability and recovery fits) and checks that the code here reproduces the reported fits; results are in `tests/equivalence_report.md`.

## Statistical analyses

Knit or run the notebooks from the repository root. They read `results/model_outputs/<model>/params.csv` and `trials.csv`, `results/model_comparison.txt`, `results/prior_predictive/`, and `results/identifiability/`, all produced by the MATLAB pipeline, so the notebooks can be run without MATLAB.

The questionnaire and assessment data (`data/data_AD.sav`) are not included because approval for sharing them is pending.
