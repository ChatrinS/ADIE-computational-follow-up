function [joint, sweep] = run_prior_predictive(fitsDir, dataDir, outDir, nDraw, fast)
% Prior predictive checks for every participant, and the summaries in
% Supplementary Tables B14 and B15.
%
%   [joint, sweep] = run_prior_predictive()
%   [joint, sweep] = run_prior_predictive(fitsDir, dataDir, outDir, nDraw, fast)
%
% fitsDir - default ../results/model_fits
% dataDir - default ../data/training (defines the participants)
% outDir  - default ../results/prior_predictive
% nDraw   - default 100 joint draws per model and participant
% fast    - default 0 (SPM solver); 1 uses ../fast
%
% joint - per model (Table B15), number of participants whose observed accuracy,
%         P('in sync') or change in accuracy (last - first session) lies outside
%         the 95% prior predictive interval (2.5th-97.5th percentiles of the draws)
% sweep - Model 11 sweeps (Table B14), averaged over participants at each z

codeDir = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(fitsDir); fitsDir = fullfile(codeDir, '..', 'results', 'model_fits'); end
if nargin < 2 || isempty(dataDir); dataDir = fullfile(codeDir, '..', 'data', 'training'); end
if nargin < 3 || isempty(outDir);  outDir  = fullfile(codeDir, '..', 'results', 'prior_predictive'); end
if nargin < 4 || isempty(nDraw);   nDraw   = 100; end
if nargin < 5; fast = 0; end
if ~isfolder(outDir); mkdir(outDir); end
addpath(codeDir); if fast; addpath(fullfile(codeDir, '..', 'fast')); end    % on the client path before the parfor, so the workers see it

files = dir(fullfile(dataDir, '*.csv'));
subjects = erase({files.name}, '.csv');
nS = numel(subjects);

% Seeds that reproduce the reported draws: position among the first 48
% participants (0 for the 6 added later), plus a per-model offset. Models 2, 4
% and 5 were re-run with the .15 eta prior using seeds 1-3 for everyone.
first48 = {'ADIE002','ADIE005','ADIE018','ADIE058','ADIE073','ADIE082','ADIE094','ADIE113','ADIE116', ...
    'ADIE118','ADIE125','ADIE126','ADIE145','ADIE148','ADIE149','ADIE152','ADIE157','ADIE166','ADIE169', ...
    'ADIE178','ADIE179','ADIE184','ADIE185','ADIE198','ADIE199','ADIE200','ADIE203','ADIE211','ADIE217', ...
    'ADIE220','ADIE225','ADIE227','ADIE234','ADIE235','ADIE238','ADIE242','ADIE247','ADIE251','ADIE252', ...
    'ADIE256','ADIE262','ADIE277','ADIE285','ADIE286','ADIE287','ADIE288','ADIE303','ADIE311'};
[~, seed] = ismember(subjects, first48);           % 0 if not among the 48
offset = [1 1 3 2 3 6 7 8 9 10 11 12];          % Models 1-12
rerun  = [2 4 5];                                % Models with a common seed

S = cell(nS, 1);
parfor s = 1:nS
    sm = repmat(seed(s), 1, 12); sm(rerun) = 0;   %#ok<PFBNS>
    S{s} = prior_predictive(fitsDir, subjects{s}, nDraw, sm, fast, [], offset);
end
save(fullfile(outDir, 'prior_predictive.mat'), 'S', 'subjects');

% Table B15
models = {S{1}.joint.model};
stats = {'acc', 'psync', 'dAcc'};
out = zeros(numel(models), numel(stats));
for m = 1:numel(models)
    for s = 1:nS
        for k = 1:numel(stats)
            sim = S{s}.joint(m).(stats{k});
            o = S{s}.obs.(stats{k});
            out(m, k) = out(m, k) + (o < prctile(sim, 2.5) || o > prctile(sim, 97.5));
        end
    end
end
joint = [table(models', 'VariableNames', {'model'}) array2table(out, 'VariableNames', stats)];

% Table B14 (Model 11)
sw = vertcat(S{1}.sweep);
for s = 2:nS; sw = [sw; S{s}.sweep]; end %#ok<AGROW>
sw = sw(strcmp(sw.model, 'IP1_IP2_pS_etaLower'), :);
sweep = groupsummary(sw, {'param', 'z'}, 'mean', {'value', 'expAcc', 'accFirst', 'accLast', 'pSync', 'ip1End', 'ip2End'});

writetable(joint, fullfile(outDir, 'joint_outside_pi.csv'));
writetable(sweep, fullfile(outDir, 'sweep_M11.csv'));
end
