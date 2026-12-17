function T = collect_model_outputs(fitDir, dataDir, outDir, simulate, fast)
% Parameter estimates, derived quantities and trial-wise model beliefs for one
% fitted model, written as CSV files for the R analyses.
%
%   T = collect_model_outputs(fitDir, dataDir, outDir)
%   T = collect_model_outputs(fitDir, dataDir, outDir, simulate, fast)
%
% fitDir   - folder of <ID>.out.mat files for one model
% dataDir  - folder of the participants' <ID>.csv files ('' = params.csv only)
% outDir   - output folder
% simulate - default false; true also writes outDir/sim/<ID>.csv, a synthetic
%            dataset with responses sampled from the fitted model
% fast     - default 0 (spm_MDP_VB_X_HDT); 1 uses ../fast/hdt_solve_batch
%
% params.csv - Participant, posterior means (0-1 scale), F,
%              IP1_prec, IP2_prec : initial precisions (= IP1, IP2; not rectified)
%              IP2_end            : precision weighting after the last trial
%              dIP2               : IP2_end - IP2_prec
%              IP1_end, dIP1      : same for the afferent precision
%              ppc_acc            : proportion of trials on which the model gives > .5 to the response made
%              ppc_p              : mean probability of the response made
% trials.csv - the participant's rows plus trial (slot 1-240), Qsync, pResp
%              (posterior probability of the response made), posteriorPrecision,
%              IP2_derived, IP1_derived

if nargin < 4; simulate = false; end
if nargin < 5; fast = 0; end
if ~isfolder(outDir); mkdir(outDir); end
if simulate && ~isfolder(fullfile(outDir, 'sim')); mkdir(fullfile(outDir, 'sim')); end

files = dir(fullfile(fitDir, '*.out.mat'));
T = table(); TR = table();
for s = 1:numel(files)
    subject = erase(files(s).name, '.out.mat');
    L   = load(fullfile(fitDir, files(s).name));
    DCM = L.output{3};
    opt = DCM.M.mdp.fit_options;
    fields = fieldnames(DCM.M.pE);

    R  = hdt_forward(DCM.M, spm_vec(DCM.Ep), DCM.U, fast);
    nT = DCM.M.mdp.N_trials;
    action = DCM.M.mdp.action(:);
    Qsync  = R.Qsync;                                                  % Q(s2 = sync) at response time
    pResp  = Qsync; pResp(action == 1) = 1 - Qsync(action == 1);       % probability of the response made

    row = table({subject}, 'VariableNames', {'Participant'});
    for i = 1:numel(fields); row.(fields{i}) = 1/(1 + exp(-DCM.Ep.(fields{i}))); end   % p = sigmoid(theta)
    row.F = DCM.F;
    if opt.is_hier; row.IP1_prec = row.IP1; else; row.IP1_prec = NaN; end
    row.IP2_prec = row.IP2;
    row.IP2_end  = R.ip2End;
    row.dIP2     = row.IP2_end - row.IP2_prec;                          % unrectified; R recomputes from rectified values
    if opt.is_hier
        row.IP1_end = R.ip1End;
        if isfield(opt, 'IP1Change')
            row.IP1_end = min(row.IP1 + (max(DCM.M.mdp.block) - 1) * row.IP1Change, 1);   % prescribed, last session
        end
    else
        row.IP1_end = NaN;
    end
    row.dIP1    = row.IP1_end - row.IP1_prec;
    row.ppc_acc = mean(pResp > 0.5);
    row.ppc_p   = mean(pResp);
    row.nTrials = nT;
    T = [T; row]; %#ok<AGROW>

    if isempty(dataDir); continue; end                                 % parameters only
    D = readtable(fullfile(dataDir, [subject '.csv']));
    D.Participant = repmat({subject}, height(D), 1);
    blk = D.day * 2 + D.isExercise; within = zeros(height(D), 1);
    for b = unique(blk)'; k = blk == b; within(k) = (1:sum(k))'; end
    D.trialRunning = (1:height(D))';
    D.trial = (D.day - 1) * 40 + D.isExercise * 20 + within;           % slot 1-240, matches the confidence workbook
    D.correct = double(D.inSync == D.response);
    D.Qsync = Qsync; D.pResp = pResp;
    D.posteriorPrecision = max(Qsync, 1 - Qsync);
    D.IP2_derived = R.ip2(:, 1);
    if opt.is_hier; D.IP1_derived = repmat(row.IP1, height(D), 1); else; D.IP1_derived = nan(height(D), 1); end
    D.session = arrayfun(@(d, e) sprintf('%d%s', d, repmat('E', 1, e)), D.day, D.isExercise, 'UniformOutput', false);
    TR = [TR; D]; %#ok<AGROW>

    if simulate
        rs = RandStream('mt19937ar', 'Seed', 1000 + s);
        S = readtable(fullfile(dataDir, [subject '.csv']));
        S.response = double(rand(rs, nT, 1) < Qsync);                  % response ~ Bernoulli(Q(sync))
        writetable(S, fullfile(outDir, 'sim', [subject '.csv']));
    end
end
writetable(T,  fullfile(outDir, 'params.csv'));
if ~isempty(TR); writetable(TR, fullfile(outDir, 'trials.csv')); end
end
