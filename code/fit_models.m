function F = fit_models(dataDir, resultsDir, models, subjects, fast)
% Fit models to every participant (Variational Laplace, one fit per model x participant).
%
%   F = fit_models()                                   % 12 models, all training files
%   F = fit_models(dataDir, resultsDir, models, subjects, fast)
%
% dataDir    - default ../data/training (one <ID>.csv per participant)
% resultsDir - default ../results/model_fits; fits go to <resultsDir>/<model>/<ID>.out.mat
% models     - default hdt_model_set() (Table 2)
% subjects   - default: all files in dataDir
% fast       - default 0 (SPM solver); 1 uses the batched solver in ../fast
%
% Skips fits already on disk. Uses parfor if a pool is open. Returns F
% (participants x models free energies) and writes <resultsDir>/F_matrix.csv
% and <resultsDir>/<model>/combine_fits.csv (posterior means, 0-1 scale, and F).
% SPM solver: 10-60 min per fit; fast = 1: seconds.

codeDir = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(dataDir);    dataDir    = fullfile(codeDir, '..', 'data', 'training'); end
if nargin < 2 || isempty(resultsDir); resultsDir = fullfile(codeDir, '..', 'results', 'model_fits'); end
if nargin < 3 || isempty(models);     models     = hdt_model_set(); end
if nargin < 4 || isempty(subjects)
    files = dir(fullfile(dataDir, '*.csv'));
    subjects = erase({files.name}, '.csv');
end
if nargin < 5; fast = 0; end

names = cellfun(@(m) strjoin(m, '_'), models, 'UniformOutput', false);

% every (model, participant) pair still to fit
[mi, si] = ndgrid(1:numel(models), 1:numel(subjects));
todo = false(numel(mi), 1);
for k = 1:numel(mi)
    todo(k) = ~isfile(fullfile(resultsDir, names{mi(k)}, [subjects{si(k)} '.out.mat']));
end
mi = mi(todo); si = si(todo);
fprintf('%d fits to run\n', numel(mi));

parfor k = 1:numel(mi)
    fitQuietly(subjects{si(k)}, models{mi(k)}, dataDir, fullfile(resultsDir, names{mi(k)}), fast);
end

%% Collect posterior means and free energies
F = nan(numel(subjects), numel(models));
for m = 1:numel(models)
    tab = table();
    for s = 1:numel(subjects)
        fn = fullfile(resultsDir, names{m}, [subjects{s} '.out.mat']);
        if ~isfile(fn); continue; end
        d = load(fn);
        F(s, m) = d.output{3}.F;
        tab = [tab; [table(subjects(s), 'VariableNames', {'Participant'}) d.output{2} table(F(s, m), 'VariableNames', {'F'})]]; %#ok<AGROW>
    end
    if ~isempty(tab); writetable(tab, fullfile(resultsDir, names{m}, 'combine_fits.csv')); end
end
Ft = [table(subjects(:), 'VariableNames', {'Participant'}) array2table(F, 'VariableNames', names)];
writetable(Ft, fullfile(resultsDir, 'F_matrix.csv'));
end

function fitQuietly(subject, model, dataDir, outDir, fast) %#ok<INUSD>
evalc('fit_single_subject(subject, model, dataDir, outDir, fast);');   % silence spm_nlsi_Newton output
end
