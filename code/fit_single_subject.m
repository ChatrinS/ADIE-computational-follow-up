function output = fit_single_subject(subject, model, dataDir, resultsDir, fast)
% Fit one HDT model to one participant's training responses.
%
%   output = fit_single_subject(subject, model, dataDir, resultsDir)
%   output = fit_single_subject(subject, model, dataDir, resultsDir, fast)
%
% subject    - participant ID (file name without .csv)
% model      - model specification from hdt_model_set, e.g. {'IP1' 'IP2' 'pS' 'etaLower'}
% dataDir    - folder containing <subject>.csv (columns inSync, response, day)
% resultsDir - <subject>.out.mat is written here
% fast       - optional, default 0; 1 uses the batched solver (near-identical fits; see tests/equivalence_report.md)
%
% output = {prior means, posterior means (0-1 scale), fitted DCM, input DCM}

if nargin < 5; fast = 0; end

[field, opt] = hdt_model_options(model);

dat = readtable(fullfile(dataDir, [subject '.csv']));
nT  = height(dat);

observations = dat.inSync + 2;                    % o at tau = 2, 3: 2 = async, 3 = sync
actions      = dat.response + 1;                  % 1 = 'out of sync', 2 = 'in sync'

%% Estimation priors, 0-1 scale (Supplementary Table A3)
P.IP2   = 0.625;                                  % initial precision weighting
P.pS    = 0.50;                                   % prior bias; fixed at .50 when not estimated
P.etaA  = 1;                                      % learning rate for a2; fixed at 1 unless estimated
P.etaD  = 1;
P.omega = 0.95;                                   % forgetting rate for a2 (not estimated)
if opt.is_hier;                  P.IP1       = 0.75; end   % afferent signal precision
if any(strcmp(field, 'etaA'));    P.etaA      = 0.15; end   % single-level models 2, 4, 5
if any(strcmp(field, 'etaD'));    P.etaD      = 0.25; end
if any(strcmp(field, 'etaLower')); P.etaLower = 0.50; end
if any(strcmp(field, 'IP1Change')); P.IP1Change = 0.10; end

%% Model template and data
mdp             = HDT_model(P, opt);
mdp.fit_options = opt;
mdp.N_trials    = nT;
mdp.action      = actions;
mdp.block       = dat.day;                        % session (1-6)

o_all = ones(nT, 3);                              % o_tau: 1 = start, 2 = async, 3 = sync
o_all(:, 2) = observations;                       % tau = 2: cardiac-tone stimulus
if opt.is_feedback
    o_all(:, 3) = observations;                   % tau = 3: feedback
end

DCM.MDP   = mdp;
DCM.field = field;
DCM.U     = num2cell(o_all, 2)';
DCM.Y     = repmat({1}, 1, nT);                   % unused placeholder
DCM.fast  = fast;

DCM_fit = HDT_invert(DCM);

%% Back to the 0-1 scale
names     = fieldnames(DCM_fit.M.pE);
prior     = zeros(1, numel(names));
posterior = zeros(1, numel(names));
for i = 1:numel(names)
    prior(i)     = 1/(1 + exp(-DCM_fit.M.pE.(names{i})));
    posterior(i) = 1/(1 + exp(-DCM_fit.Ep.(names{i})));
end
prior     = array2table(prior,     'VariableNames', names);
posterior = array2table(posterior, 'VariableNames', names);

output = {prior posterior DCM_fit DCM};
if ~isfolder(resultsDir); mkdir(resultsDir); end
save(fullfile(resultsDir, [subject '.out.mat']), 'output');
end
