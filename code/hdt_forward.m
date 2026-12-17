function R = hdt_forward(M, theta, U, fast)
% Run the model forward on one participant's trial sequence for one or more
% parameter vectors, and return trial-wise beliefs and precisions.
%
%   R = hdt_forward(M, theta, U)
%   R = hdt_forward(M, theta, U, fast)
%
% M     - model structure of a fitted DCM (M.pE gives parameter order, M.mdp the template)
% theta - np x N parameter vectors on the logit scale (e.g. spm_vec(DCM.Ep))
% U     - 1 x nTrials cell of outcome rows (DCM.U)
% fast  - default 0 (spm_MDP_VB_X_HDT); 1 uses ../fast/hdt_solve_batch
%
% R.Qsync  - nT x N  Q(s2 = sync) at tau = 2, t = 2 (response probability)
% R.L      - 1 x N   sum_t log Q(s2 = response_t)
% R.ip2    - nT x N  precision weighting used on each trial: mean(A2(2,1,2), A2(3,2,2)), A2 = norm(a2)
% R.ip2End - 1 x N   precision weighting after the last trial
% R.ip1    - nT x N  afferent precision mean(A1(2,2), A1(3,3)), A1 = norm(a1), at the
%                    lower-level solve of tau = 3 (hierarchical models)
% R.ip1End - 1 x N   afferent precision after the last trial
% R.dSync  - nT x N  prior P(sync) used on each trial, norm(d)(2) (or D(2) without learning)

if nargin < 4; fast = 0; end
fields = fieldnames(M.pE);
N  = size(theta, 2);
nT = M.mdp.N_trials;
opt = M.mdp.fit_options;

R.Qsync = nan(nT, N); R.L = nan(1, N);
R.ip2 = nan(nT, N); R.ip2End = nan(1, N);
R.ip1 = nan(nT, N); R.ip1End = nan(1, N);
R.dSync = nan(nT, N);

normc = @(A) A ./ sum(A, 1);                          % spm_norm for strictly positive columns

if fast
    MDPs = [];
    for n = 1:N
        P = spm_unvec(theta(:, n), M.pE);
        mdp = M.mdp;
        for i = 1:numel(fields); mdp.(fields{i}) = 1/(1+exp(-P.(fields{i}))); end   % p = sigmoid(theta)
        tmp = HDT_model(mdp, opt); tmp.fit_options = opt;
        if n == 1; MDPs = tmp; else; MDPs(n) = tmp; end %#ok<AGROW>
    end
    oAll = cell2mat(U');
    trials = struct('o', oAll(:, 2), 'block', M.mdp.block(:), 'action', M.mdp.action(:));
    S = hdt_solve_batch(MDPs, trials, struct('store', true));
    R.Qsync = reshape(S.Qresp(2, :, :), nT, N);
    R.L     = S.L;
    R.ip2   = reshape(mean(cat(1, S.A2n_trial(2, 1, 2, :, :), S.A2n_trial(3, 2, 2, :, :)), 1), nT, N);
    if opt.A_learning
        a = normc(S.a2(:, :, 2, :));
        R.ip2End = reshape((a(2, 1, 1, :) + a(3, 2, 1, :)) / 2, 1, N);
    else
        R.ip2End = R.ip2(end, :);
    end
    if opt.is_hier
        R.ip1    = reshape(mean(cat(1, S.A1n_trial(2, 2, :, :), S.A1n_trial(3, 3, :, :)), 1), nT, N);
        a1 = normc(S.a1);
        R.ip1End = reshape((a1(2, 2, :) + a1(3, 3, :)) / 2, 1, N);
    end
    R.dSync = reshape(S.D1n_trial(2, :, :), nT, N);
    return
end

for n = 1:N
    P = spm_unvec(theta(:, n), M.pE);
    mdp = M.mdp;
    for i = 1:numel(fields); mdp.(fields{i}) = 1/(1+exp(-P.(fields{i}))); end       % p = sigmoid(theta)
    MDP0 = hdt_mdp_array(mdp, U);                                                 % inputs, trial by trial
    MDP  = spm_MDP_VB_X_HDT(MDP0);                                                % outputs, after learning on each trial

    for t = 1:nT
        q = MDP(t).xn{1,1}(16, :, 2, 2);                                          % Q(s2) at tau = 2, t = 2
        R.Qsync(t, n) = q(2);
        if opt.A_learning
            if t == 1; a = MDP0(1).a{1}; else; a = MDP(t - 1).a{1}; end           % counts in use on trial t
        else
            a = MDP0(1).A{1};
        end
        A = normc(a(:, :, 2));
        R.ip2(t, n) = (A(2, 1) + A(3, 2)) / 2;                                    % IP2_t
        if opt.D_learning
            if t == 1; d = MDP0(1).d{1}; else; d = MDP(t - 1).d{1}; end
            d = d / sum(d); R.dSync(t, n) = d(2);                                 % prior P(sync) on trial t
        else
            R.dSync(t, n) = MDP0(1).D{1}(2) / sum(MDP0(1).D{1});
        end
        if opt.is_hier
            a1 = MDP(t).mdp(2).a{1};                                              % a1 entering the lower solve at tau = 3
            A1 = normc(a1);
            R.ip1(t, n) = (A1(2, 2) + A1(3, 3)) / 2;                              % IP1_t
        end
    end
    R.L(n) = sum(log(arrayfun(@(t) MDP(t).xn{1,1}(16, MDP(t).action, 2, 2), 1:nT) + eps));
    if opt.A_learning
        A = normc(MDP(end).a{1}(:, :, 2));
        R.ip2End(n) = (A(2, 1) + A(3, 2)) / 2;                                    % IP2 after the last trial
    else
        R.ip2End(n) = R.ip2(end, n);
    end
    if opt.is_hier
        A1 = normc(MDP(end).mdp(end).a{1});
        R.ip1End(n) = (A1(2, 2) + A1(3, 3)) / 2;                                  % IP1 after the last trial
    end
end
end
