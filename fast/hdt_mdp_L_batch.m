function L = hdt_mdp_L_batch(Pmat, M, U, Y)
% Batched log-likelihood of HDT responses for several parameter vectors.
%
%   L = hdt_mdp_L_batch(Pmat, M, U, Y)
%
% Pmat - np x N matrix; each column is a parameter vector in the (logit)
%        estimation space, ordered as spm_vec(M.pE)
% M    - model structure from HDT_invert (M.pE, M.mdp)
% U    - 1 x N_trials cell of outcome rows (as DCM.U)
% Y    - unused (responses are taken from M.mdp.action), kept for signature
% L    - 1 x N log-likelihoods, same as calling spm_mdp_L on each column
%
% Same parameter transforms as spm_mdp_L in HDT_invert.m; all columns are
% then solved together by hdt_solve_batch.

N      = size(Pmat, 2);
mdp    = M.mdp;
fields = fieldnames(M.pE);
logitFields = {'IP1', 'IP2', 'pS', 'etaA', 'etaD', 'etaLower', 'omega', 'IP1Change'};

MDPs = [];
for n = 1:N
    P = spm_unvec(Pmat(:, n), M.pE);
    m = mdp;
    for i = 1:numel(fields)
        if any(strcmp(fields{i}, logitFields))
            m.(fields{i}) = 1 / (1 + exp(-P.(fields{i})));     % theta = sigmoid(P): bounded 0-1
        else
            m.(fields{i}) = exp(P.(fields{i}));                % theta = exp(P): positive
        end
    end
    tmp = HDT_model(m, m.fit_options);                         % generative model for this column (spm_MDP_check inside)
    tmp.fit_options = m.fit_options;
    if n == 1; MDPs = tmp; else; MDPs(n) = tmp; end %#ok<AGROW>
end

oAll = cell2mat(U');                                           % N_trials x 3 outcome rows
trials.o      = oAll(:, 2);
trials.block  = mdp.block(:);
trials.action = mdp.action(:);

R = hdt_solve_batch(MDPs, trials);
L = R.L;

% diagnostic printout for the central column, mirroring spm_mdp_L
if ~isfield(M, 'noprint') || ~M.noprint
    fprintf('batch of %d likelihoods | LL(central): %f\n', N, L(1));
end
end
