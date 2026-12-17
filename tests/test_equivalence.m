function out = test_equivalence(stage, subjects, models)
% Compare the SPM solver (spm_MDP_VB_X_HDT + spm_nlsi_Newton) with the batched
% solver in ../fast on a few participants, for each step of the pipeline.
%
%   out = test_equivalence(stage)
%   out = test_equivalence(stage, subjects, models)
%
% stage    - 'forward'         one forward pass per model at the posterior means
%            'fit'             fit the models to the empirical data, SPM vs fast
%            'simulate'        synthetic datasets from Model 11, SPM vs fast
%            'identifiability' fit the models to the reported Model 11 synthetic
%                              data (includes the Model 11 refits used for recovery)
%            'regression'      refit with this code (fast) and compare with the
%                              reported fits in ../results/model_fits
%            'report'          collect everything into results_*.csv
% subjects - default {'ADIE002', 'ADIE073', 'ADIE200', 'ADIE316'}
%            (6, 6, 3 and 1 training sessions)
% models   - indices into hdt_model_set (default all 12)
%
% Outputs go to tests/output/<stage>. The SPM fits take 10-60 min each;
% run with a parallel pool open.

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'code'), fullfile(here, '..', 'fast'));
if nargin < 2 || isempty(subjects); subjects = {'ADIE002', 'ADIE073', 'ADIE200', 'ADIE316'}; end
if nargin < 3 || isempty(models); models = 1:12; end
mset   = hdt_model_set(); mset = mset(models);
names  = cellfun(@(m) strjoin(m, '_'), mset, 'UniformOutput', false);
dataDir = fullfile(here, '..', 'data', 'training');
ref     = fullfile(here, '..', 'results', 'model_fits');       % reported fits
outDir  = fullfile(here, 'output');
m11     = 'IP1_IP2_pS_etaLower';
simDir  = fullfile(here, '..', 'results', 'identifiability', m11, 'sim');   % reported synthetic data

switch stage
    case 'forward'
        rows = {};
        for m = 1:numel(names)
            for s = 1:numel(subjects)
                d = load(fullfile(ref, names{m}, [subjects{s} '.out.mat'])); DCM = d.output{3};
                th = spm_vec(DCM.Ep);
                A = hdt_forward(DCM.M, th, DCM.U, 0);
                B = hdt_forward(DCM.M, th, DCM.U, 1);
                rows(end + 1, :) = {names{m}, subjects{s}, max(abs(A.Qsync - B.Qsync)), abs(A.L - B.L), ...
                    max(abs(A.ip2 - B.ip2)), max(abs(A.ip1 - B.ip1), [], 'omitnan'), max(abs(A.dSync - B.dSync))}; %#ok<AGROW>
            end
        end
        out = cell2table(rows, 'VariableNames', {'model', 'subject', 'maxdQ', 'dL', 'maxdIP2', 'maxdIP1', 'maxdD'});

    case 'fit'
        fit_models(dataDir, fullfile(outDir, 'fit', 'spm'),  mset, subjects, 0);
        fit_models(dataDir, fullfile(outDir, 'fit', 'fast'), mset, subjects, 1);
        out = compareFits(fullfile(outDir, 'fit', 'spm'), fullfile(outDir, 'fit', 'fast'), names, subjects);

    case 'simulate'
        src = fullfile(outDir, 'simulate', 'fits', m11);
        if ~isfolder(src); mkdir(src); end
        for s = 1:numel(subjects); copyfile(fullfile(ref, m11, [subjects{s} '.out.mat']), src); end
        A = collect_model_outputs(src, dataDir, fullfile(outDir, 'simulate', 'spm'),  true, 0);
        B = collect_model_outputs(src, dataDir, fullfile(outDir, 'simulate', 'fast'), true, 1);
        rows = {};
        for s = 1:numel(subjects)
            a = readtable(fullfile(outDir, 'simulate', 'spm',  'sim', [subjects{s} '.csv']));
            b = readtable(fullfile(outDir, 'simulate', 'fast', 'sim', [subjects{s} '.csv']));
            rows(end + 1, :) = {subjects{s}, sum(a.response ~= b.response), abs(A.IP2_end(s) - B.IP2_end(s)), abs(A.IP1_end(s) - B.IP1_end(s)), abs(A.ppc_p(s) - B.ppc_p(s))}; %#ok<AGROW>
        end
        out = cell2table(rows, 'VariableNames', {'subject', 'nResponsesDiffer', 'dIP2_end', 'dIP1_end', 'dppc_p'});

    case 'identifiability'
        fit_models(simDir, fullfile(outDir, 'identifiability', 'spm'),  mset, subjects, 0);
        fit_models(simDir, fullfile(outDir, 'identifiability', 'fast'), mset, subjects, 1);
        out = compareFits(fullfile(outDir, 'identifiability', 'spm'), fullfile(outDir, 'identifiability', 'fast'), names, subjects);

    case 'regression'
        fit_models(dataDir, fullfile(outDir, 'regression'), mset, subjects, 1);
        out = compareFits(ref, fullfile(outDir, 'regression'), names, subjects);

    case 'report'
        out = struct();
        for st = {'forward', 'fit', 'simulate', 'identifiability', 'regression'}
            fn = fullfile(outDir, ['results_' st{1} '.csv']);
            if isfile(fn); out.(st{1}) = readtable(fn); end
        end
        return
end
if ~isfolder(outDir); mkdir(outDir); end
writetable(out, fullfile(outDir, ['results_' stage '.csv']));
disp(out);
end

function T = compareFits(dirA, dirB, names, subjects)
% Posterior means, posterior variances and free energy of two sets of fits.
rows = {};
for m = 1:numel(names)
    for s = 1:numel(subjects)
        a = load(fullfile(dirA, names{m}, [subjects{s} '.out.mat'])); a = a.output{3};
        b = load(fullfile(dirB, names{m}, [subjects{s} '.out.mat'])); b = b.output{3};
        rows(end + 1, :) = {names{m}, subjects{s}, max(abs(spm_vec(a.Ep) - spm_vec(b.Ep))), ...
            max(abs(diag(full(a.Cp)) - diag(full(b.Cp)))), abs(a.F - b.F), a.F, b.F}; %#ok<AGROW>
    end
end
T = cell2table(rows, 'VariableNames', {'model', 'subject', 'maxdEp', 'maxdCp', 'dF', 'F_A', 'F_B'});
end
