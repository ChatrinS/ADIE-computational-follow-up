% Computational modelling pipeline, in the order of the manuscript.
% Run from the code folder with SPM12 on the path (spm12 and spm12/toolbox/DEM).
% fast = 0 uses the SPM routines; fast = 1 uses the batched solver in ../fast,
% which is much quicker (see tests/ for the comparison). Reported results used
% fast = 1.
% A parallel pool (parpool) is used where one is open.

fast = 1;
addpath(fullfile(pwd, '..', 'fast'));
dataDir = fullfile('..', 'data', 'training');
fitsDir = fullfile('..', 'results', 'model_fits');
outputs = fullfile('..', 'results', 'model_outputs');
names   = cellfun(@(m) strjoin(m, '_'), hdt_model_set(), 'UniformOutput', false);

%% 1. Fit the 12 models (Table 2) to every participant
fit_models(dataDir, fitsDir, [], [], fast);

%% 2. Model comparison (Table 3)
compare_models(fitsDir, fullfile('..', 'results', 'model_comparison.txt'));

%% 3. Parameter estimates and trial-wise beliefs for the R notebooks
for m = 1:numel(names)
    collect_model_outputs(fullfile(fitsDir, names{m}), dataDir, fullfile(outputs, names{m}), false, fast);
end

%% 4. Prior predictive checks (Supplementary Tables B14, B15)
run_prior_predictive(fitsDir, dataDir, fullfile('..', 'results', 'prior_predictive'), 100, fast);

%% 5. Model identifiability (Model 11) and parameter recovery (Supplementary Table B18)
identifiability(11, fitsDir, dataDir, [], fast);
parameter_recovery(11, fitsDir, [], [], fast);

%% 6. Parameter recovery for Model 9 (Supplementary Results 2.4)
identifiability(9, fitsDir, dataDir, [], fast, 9);
parameter_recovery(9, fitsDir, [], [], fast);
