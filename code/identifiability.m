function out = identifiability(generating, fitsDir, dataDir, outDir, fast, fitted)
% Model identifiability (Supplementary Results 2.2): simulate a dataset from each
% participant's estimates under the generating model, fit all 12 models to it,
% and run BMS on the synthetic data.
%
%   out = identifiability()                    % Model 11, as reported
%   out = identifiability(generating, fitsDir, dataDir, outDir, fast)
%
% generating - index into hdt_model_set (default 11)
% fitsDir    - fits to the empirical data (default ../results/model_fits)
% dataDir    - empirical data (default ../data/training)
% outDir     - default ../results/identifiability/<model>
% fast       - default 0 (SPM solver); 1 uses ../fast
% fitted     - models fitted to the synthetic data (default 1:12; [9] gives the
%              Model 9 recovery check in Supplementary Results 2.4)
%
% Simulated responses: r_t ~ Bernoulli(Q_t), Q_t from the generating model at the
% participant's posterior means, seed 1000 + participant index (collect_model_outputs).
% These fits are also used for parameter recovery (parameter_recovery.m).

codeDir = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(generating); generating = 11; end
if nargin < 2 || isempty(fitsDir); fitsDir = fullfile(codeDir, '..', 'results', 'model_fits'); end
if nargin < 3 || isempty(dataDir); dataDir = fullfile(codeDir, '..', 'data', 'training'); end
models = hdt_model_set();
name = strjoin(models{generating}, '_');
if nargin < 4 || isempty(outDir); outDir = fullfile(codeDir, '..', 'results', 'identifiability', name); end
if nargin < 5 || isempty(fast); fast = 0; end
if nargin < 6 || isempty(fitted); fitted = 1:12; end

% 1. synthetic data from the generating model's estimates
simDir = fullfile(outDir, 'sim');
if numel(dir(fullfile(simDir, '*.csv'))) < numel(dir(fullfile(fitsDir, name, '*.out.mat')))
    collect_model_outputs(fullfile(fitsDir, name), dataDir, outDir, true, fast);
end

% 2. fit all 12 models to the synthetic data
fit_models(simDir, fullfile(outDir, 'model_fits'), models(fitted), [], fast);

% 3. BMS on the synthetic data
out = [];
if numel(fitted) == 12
    out = compare_models(fullfile(outDir, 'model_fits'), fullfile(outDir, 'model_comparison.txt'));
end
end
