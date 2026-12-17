function out = compare_models(fitsDir, outFile)
% Random-effects Bayesian model selection over the 12 models (Table 3).
%
%   out = compare_models()
%   out = compare_models(fitsDir, outFile)
%
% fitsDir - default ../results/model_fits (folders <model>/<ID>.out.mat)
% outFile - default <fitsDir>/model_comparison.txt
%
% Model level: spm_BMS on the participants x models free energies, giving the
%   expected model frequencies, exceedance probabilities (xp), protected
%   exceedance probabilities (pxp) and the Bayesian omnibus risk (BOR).
% Family level: spm_compare_families, one comparison per mechanism, with all
%   12 models split into those with and without it (uniform prior over families).
% Participants with a missing fit in any model are dropped.

codeDir = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(fitsDir); fitsDir = fullfile(codeDir, '..', 'results', 'model_fits'); end
if nargin < 2 || isempty(outFile); outFile = fullfile(fitsDir, 'model_comparison.txt'); end

names = cellfun(@(m) strjoin(m, '_'), hdt_model_set(), 'UniformOutput', false);
files = dir(fullfile(fitsDir, names{1}, '*.out.mat'));
subjects = erase({files.name}, '.out.mat');
F = nan(numel(subjects), numel(names));
for m = 1:numel(names)
    for s = 1:numel(subjects)
        fn = fullfile(fitsDir, names{m}, [subjects{s} '.out.mat']);
        if isfile(fn); d = load(fn); F(s, m) = d.output{3}.F; end   % free energy approximation to log evidence
    end
end
keep = all(~isnan(F), 2);
F = F(keep, :); subjects = subjects(keep);

%% Model level
rng(0);                                                         % xp is estimated by sampling
[alpha, exp_r, xp, pxp, bor] = spm_BMS(F);
out.F = F; out.subjects = subjects; out.names = names;
out.models = table((1:numel(names))', names(:), mean(F)', exp_r(:), xp(:), pxp(:), ...
    'VariableNames', {'model', 'name', 'meanF', 'exp_r', 'xp', 'pxp'});
out.alpha = alpha; out.bor = bor;

%% Family level (Table 3): every model is assigned to the family with or without
% the mechanism, and the two families are compared (uniform family prior)
fams = {'IP2 learning',        [2 4 5 7 9 10 11 12];
        'Prior-bias learning', [5 10];
        'Afferent precision',  [6 7 8 9 10 11 12];
        'IP1 learning',        [11 12]};
rows = cell(size(fams, 1), 5);
for k = 1:size(fams, 1)
    pres = fams{k, 2};
    fam = struct('partition', 1 + ismember(1:numel(names), pres), ...    % 1 = absent, 2 = present
                 'names', {{'absent', 'present'}}, 'infer', 'RFX');
    rng(0);
    [~, famOut] = evalc('spm_compare_families(F, fam)');
    [xpWin, w] = max(famOut.xp);
    rows(k, :) = {fams{k, 1}, mat2str(pres), famOut.exp_r(2), fam.names{w}, xpWin};
end
out.families = cell2table(rows, 'VariableNames', {'mechanism', 'present', 'P_present', 'winner', 'xp'});

%% Report
fid = fopen(outFile, 'w');
fprintf(fid, '%d participants\n\nModel level\n', numel(subjects));
for m = 1:numel(names)
    fprintf(fid, '%2d %-26s meanF %8.2f  E[r] %.3f  xp %.3f  pxp %.3f\n', m, names{m}, mean(F(:, m)), exp_r(m), xp(m), pxp(m));
end
fprintf(fid, 'BOR %.3g\n\nFamily level\n', bor);
for k = 1:size(rows, 1)
    fprintf(fid, '%-20s present %-20s P(present) %.3f  winner %-7s xp %.4f\n', rows{k, :});
end
fclose(fid);
type(outFile);
end
