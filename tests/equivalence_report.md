# SPM solver vs fast solver: equivalence tests

`tests/test_equivalence.m` compares the SPM implementation (`code/spm_MDP_VB_X_HDT.m` with `spm_nlsi_Newton`) against the batched solver (`fast/hdt_solve_batch.m` with `spm_nlsi_Newton_batch`). It uses four participants, chosen to cover different numbers of training sessions: ADIE002 (6), ADIE073 (6), ADIE200 (3) and ADIE316 (1). All 12 models are tested. The per-row results are in `tests/output/results_<stage>.csv`.

| Stage | What is compared | Rows | Result |
|---|---|---|---|
| `forward` | One forward pass at the reported posterior means: Q(sync) on each trial, log-likelihood, and the IP₂, IP₁ and d trajectories | 48 | **Identical** (all differences exactly 0) |
| `regression` | Refit with this code (fast) against the reported fits in `results/model_fits` | 48 | **Identical** (ΔEp = ΔCp = ΔF = 0) |
| `simulate` | Model 11 synthetic responses, end-of-training IP₂ and IP₁, and posterior predictive probability | 4 | **Identical** (0 responses differ) |
| `fit` | Fits to the empirical data, SPM vs fast | 48 | **Near-identical**: max \|ΔEp\| = 3.4 × 10⁻⁴, max \|ΔF\| = 1.9 × 10⁻⁴ |
| `identifiability` | Fits of all 12 models to the reported Model 11 synthetic data, SPM vs fast | 48 | 45 near-identical (\|ΔF\| < .005); 3 differ (see below) |

The fast solver reproduces the SPM forward pass exactly. Fits differ only through the optimiser: the two solvers sum terms in a different order, so floating-point rounding differs. The Newton steps therefore follow slightly different paths, and on the empirical data they end within 10⁻³ of each other.

**The three identifiability fits that differ.** These are Model 11 for ADIE073 and ADIE002 and Model 12 for ADIE073. In each case the SPM path reached a higher free energy: ΔF = 5.59, 0.28 and 1.57, and |ΔEp| up to .46. These three fits are on synthetic data and have weakly identified parameters, where small differences in the path can lead to different local optima. The fast fits reproduce the reported identifiability fits exactly.

Run the tests with `tests/run_equivalence_tests.m` and a parallel pool open. The SPM fits take 10–60 minutes each.
