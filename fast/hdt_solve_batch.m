function R = hdt_solve_batch(MDPs, trials, opts)
% Batched version of spm_MDP_VB_X_HDT for the HDT models (solves many parameter sets at once).
%
%   R = hdt_solve_batch(MDPs, trials)
%   R = hdt_solve_batch(MDPs, trials, opts)
%
% Inputs
%   MDPs   - 1 x N array of models from HDT_model, one per parameter set (e.g.
%            a participant's estimates plus finite-difference steps). All must
%            share fit_options.
%   trials - struct with fields
%              o      : nT x 1 outcome index at tau = 2 (2 = async, 3 = sync)
%              block  : nT x 1 session number (used by IP1Change models)
%              action : nT x 1 response (1 = 'out of sync', 2 = 'in sync'),
%                       optional; needed for R.L
%   opts   - optional struct: opts.store = true keeps trial-wise quantities
%
% Output R (trailing dimension indexes the N columns)
%   R.L      - 1 x N      log-likelihood sum_trials log Q(s2_{tau=2} = response)
%   R.Qresp  - 2 x nT x N posterior over {async, sync} at tau = 2, time t = 2,
%                         after the 16th VB iteration (= SPM xn{1}(16,:,2,2))
%   R.a2     - 3 x 2 x 3 x N final higher-level Dirichlet counts (if learned)
%   R.a1     - 3 x 3 x N   final lower-level Dirichlet counts (hierarchical)
%   R.d1     - 2 x N       final Dirichlet counts over initial states (if learned)
%   R.X1, R.X2, R.O, R.A2n_trial, R.A1n_trial - trial-wise quantities (opts.store)
%
% Follows the same steps as spm_MDP_VB_X_HDT for these models (T = 3, one
% policy, 16 VB iterations), so results match to rounding error. Skips the
% parts of SPM these models don't use (policy evaluation, novelty, plotting).
%
% ------------------------------------------------------------------------
% Governing equations (symbols as in Supplementary Table A1)
% ------------------------------------------------------------------------
% Likelihoods  A1 = norm(a1)              lower level,  P(o | s1)
%              A2 = norm(a2)              higher level, P(s1 | s2, time)
%              D  = norm(d)  (or D)       prior over s2 = {async, sync}
% Top-down prior over lower states at time t:
%              D1 = norm( sum_{s2,time} A2(:,s2,time) Q(s2) Q(time) )
% Lower-level inference (one state, one timestep, Ni iterations):
%              v   = ln D1 + ln A1(o,:)' - ln Q(s1)
%              F   = Q(s1)' * v / 2
%              Q(s1) <- softmax( ln Q(s1) + (v - mean(v)) / tau )
% Higher-level inference, for each tau = 1..S and each factor f in {s2, time}:
%              qL  = ln sum_{other factor} L_tau .* Q(other)      (L_tau = A2 . O_tau)
%              v   = ln prior_f + qL - ln Q_f           prior = D (tau = 1) or B*Q_f(tau-1)
%              v  += ln B'*Q_f(tau+1) + qL - ln Q_f     (backward message, tau < t only)
%              F  += Q_f' * v / 2                       (tau = 1 or tau = S)
%              F  += Q_f' * (v / 2 - qL / 2)            (otherwise; Nf = 2)
%              Q_f <- softmax( ln Q_f + (v - mean(v)) / tau )
%   Updates on iteration i are applied only where dF > exp(-8) or i > 4.
%   After each timestep t < T all Q are reset to uniform (SPM 'U' mode).
% Learning after each trial (X = retrospective posteriors after t = T):
%              a2 <- omega * a2 + etaA * (O_t (x) X1_t (x) X2_t)      t = 1..3
%              a2 entries at tau = 2 clamped from below by IP2 / 1 - IP2
%              d  <- omegaD * d + etaD * X_{t=1},   clamped by pS / 1 - pS
%   Clamps use IP2 and pS themselves, not the starting counts (50 x IP2,
%   5 x pS), as in spm_MDP_VB_X_HDT.
%              a1 <- omegaLower * a1 + etaLower * (O (x) Q(s1))      per lower solve
% Response model:  P(response = 'in sync') = Q(s2_{tau=2} = sync) at t = 2
% ------------------------------------------------------------------------

if nargin < 3; opts = struct(); end
if ~isfield(opts, 'store'); opts.store = false; end

%% Constants of the SPM scheme (defaults used by spm_MDP_VB_X_HDT)
Ni     = 16;                 % number of variational iterations            (Ni)
tauVB  = 4;                  % update time constant                         (tau)
erp    = 1;                  % update reset (HDT_model sets erp = 1)        (erp)
T      = 3;                  % timesteps per trial                          (T)
dFmin  = exp(-8);            % convergence threshold on dF                  (exp(-8))

%% Structure shared by all columns
N    = numel(MDPs);
fo   = MDPs(1).fit_options;
hier = isfield(MDPs, 'MDP');                        % two-level model
hasA2learn = isfield(MDPs, 'a');                    % Dirichlet counts on higher-level likelihood
hasDlearn  = isfield(MDPs, 'd');                    % Dirichlet counts on initial-state prior
ip1change  = isfield(fo, 'IP1Change') && fo.IP1Change == 1;

nT     = numel(trials.o);
oAll   = ones(nT, T);                               % o_tau: start, stimulus, feedback
oAll(:, 2) = trials.o;
if fo.is_feedback; oAll(:, 3) = trials.o; end       % feedback observation = stimulus

%% Gather per-column parameters and arrays
getf = @(S, name, default) reshape(cellfun(@(v) ifempty(v, default), arrayfun(@(s) getfielddef(s, name), S, 'UniformOutput', false)), 1, N);

omega      = getf(MDPs, 'omega',  0.95);            % forgetting rate, higher-level a      (omega)
omegaD     = getf(MDPs, 'omegaD', 0.90);            % forgetting rate, d                   (omegaD)
etaA       = getf(MDPs, 'etaA',   1);               % learning rate, higher-level a        (etaA)
etaD       = getf(MDPs, 'etaD',   1);               % learning rate, d                     (etaD)
IP2raw     = getf(MDPs, 'IP2',    NaN);             % IP2 in 0-1 estimation space (clamp floor)
pSraw      = getf(MDPs, 'pS',     NaN);             % pS (clamp floor for d)

A2 = catField(4, {MDPs.A}, 1);                                       % 3 x 2 x 3 x N  P(s1|s2,time), generative process
B1 = MDPs(1).B{1};                                                   % 2 x 2 transitions, sync factor
B2 = MDPs(1).B{2};                                                   % 3 x 3 transitions, time factor
D1 = catField(2, {MDPs.D}, 1);                                       % 2 x N prior over {async, sync}
D2 = catField(2, {MDPs.D}, 2);                                       % 3 x N prior over time-in-trial
if hasA2learn
    a2 = catField(4, {MDPs.a}, 1);                                     % 3 x 2 x 3 x N Dirichlet counts
end
if hasDlearn
    d1 = catField(2, {MDPs.d}, 1);                                     % 2 x N
    d2 = catField(2, {MDPs.d}, 2);                                     % 3 x N
end

sB1 = normCols(normCols(B1));   rB1 = normCols(normCols(B1)');       % forward / backward transition messages (sync)
sB2 = normCols(normCols(B2));   rB2 = normCols(normCols(B2)');       % forward / backward transition messages (time)

if hier
    low        = [MDPs.MDP];
    a1         = catField(3, {low.a}, 1);                                     % 3 x 3 x N lower-level Dirichlet counts
    etaLower   = getf(low, 'etaLower',   1);        % learning rate, lower-level a         (etaLower)
    omegaLower = getf(low, 'omegaLower', 0.99);     % forgetting rate, lower-level a       (omegaLower)
    if ip1change
        IP1raw    = getf(MDPs, 'IP1', NaN);
        IP1Change = getf(MDPs, 'IP1Change', NaN);
    end
end

%% Preallocate outputs
Qresp = zeros(2, nT, N);                            % Q(s2_{tau=2}) at t = 2, iteration 16
if opts.store
    R.X1 = zeros(2, T, nT, N); R.X2 = zeros(3, T, nT, N); R.O = zeros(3, T, nT, N);
    R.A2n_trial = zeros(3, 2, 3, nT, N);
    R.D1n_trial = zeros(2, nT, N);
    if hier; R.A1n_trial = zeros(3, 3, nT, N); end
end

col = @(v) reshape(v, 1, 1, N);                     % broadcast a 1 x N parameter over a 2-D x N array
col4 = @(v) reshape(v, 1, 1, 1, N);                 % ... over a 3-D x N array

%% Trial loop (sequential: Dirichlet counts carry over)
for tr = 1:nT

    % per-trial likelihoods and priors from current Dirichlet counts
    if hasA2learn; A2n = normCols(a2); else; A2n = normCols(A2); end   % A2 = norm(a2)
    if hasDlearn;  D1n = normCols(d1); D2n = normCols(d2);            % D  = norm(d)
    else;          D1n = normCols(D1); D2n = normCols(D2); end

    if hier && ip1change
        % IP1Change: lower-level likelihood prescribed per session, re-imposed every trial
        IP1s = IP1raw + (trials.block(tr) - 1) .* IP1Change;             % IP1_session = IP1 + (s - 1) IP1Change
        prec = min(IP1s, 1);                                               % precision used in session s, capped at 1
        a1 = zeros(3, 3, N);
        a1(1, 1, :) = 1;
        a1(2, 2, :) = prec;  a1(3, 2, :) = 1 - prec;
        a1(2, 3, :) = 1 - prec;  a1(3, 3, :) = prec;
    end

    % initialise posteriors: x(:,1) = D, other taus uniform
    x1 = repmat(1/2, [2, T, N]); x1(:, 1, :) = reshape(D1n, 2, 1, N);     % Q(s2) for tau = 1..3
    x2 = repmat(1/3, [3, T, N]); x2(:, 1, :) = reshape(D2n, 3, 1, N);     % Q(time) for tau = 1..3
    X1 = zeros(2, T, N); X1(:, 1, :) = reshape(D1n, 2, 1, N);             % Bayesian model averages (Np = 1 => X = x)
    X2 = zeros(3, T, N); X2(:, 1, :) = reshape(D2n, 3, 1, N);
    O  = zeros(3, T, N);                                                   % outcome likelihoods O_t over {start, async, sync}
    Lt = zeros(2, 3, T, N);                                                % L_t(s2, time) = sum_o A2(o,s2,time) O_t(o)

    for t = 1:T
        ot = oAll(tr, t);

        %% Outcome likelihood O_t
        if hier
            % top-down empirical prior over lower-level states: D1 = norm(link * A2 . {Q(s2), Q(time)})
            xq1 = X1(:, t, :); xq2 = X2(:, t, :);
            pred = sum(A2n .* reshape(xq1, [1, 2, 1, N]), 2);              % sum over s2
            pred = sum(pred .* reshape(xq2, [1, 1, 3, N]), 3);             % sum over time
            Dlow = normCols(reshape(pred, 3, N));                           % spm_norm(mdp.D)

            A1n  = normCols(a1);                                            % A1 = norm(a1)
            Llow = reshape(A1n(ot, :, :), 3, N);                            % L = A1(o,:)' (likelihood of each s1)

            % lower-level variational iterations (single state, single timestep)
            xl = normalisedSoftmax(spmLog(Dlow) / erp);                     % x <- softmax(ln x / erp), x = D1
            G  = zeros(1, N); dF = ones(1, N);
            for i = 1:Ni
                cond = dF > dFmin | i > 4;                                  % evaluate gradients if dF > exp(-8) or i > 4
                sx   = xl;                                                  % current Q(s1)
                qL   = spmLog(Llow);                                        % ln A1(o,:)'
                qx   = spmLog(sx);                                          % ln Q(s1)
                px   = spmLog(Dlow);                                        % ln D1 (forward message; no backward: S = 1)
                v    = px + qL - qx;                                        % v = ln D1 + ln A1(o,:)' - ln Q(s1)
                Fi   = sum(sx .* (0.5 * v), 1);                             % F = Q(s1)' * v / 2
                v    = v - mean(v, 1);                                      % v <- v - mean(v)
                sxn  = normalisedSoftmax(qx + v / tauVB);                   % Q(s1) <- softmax(ln Q(s1) + v / tau)
                xl(:, cond) = sxn(:, cond);                                 % apply update where condition holds
                F = Fi; F(~cond) = G(~cond);                                % otherwise F = G (unchanged)
                if i > 1; dF = F - G; end                                   % dF = F - G
                G = F;
            end
            O(:, t, :) = reshape(xl, 3, 1, N);                              % O_t = link' * Q(s1)

            % lower-level learning (Dirichlet counts on A1), one update per lower solve
            da = zeros(3, 3, N);
            da(ot, :, :) = reshape(xl, 1, 3, N);                            % da = o (x) Q(s1)   (rows o, cols s1)
            da = da .* (a1 > 0);                                            % only where prior counts are non-zero
            a1 = a1 .* col(omegaLower) + da .* col(etaLower);               % a1 <- omegaLower * a1 + etaLower * da
        else
            O(ot, t, :) = 1;                                                % O_t = one-hot(o_t)
        end

        % likelihood over hidden states: L_t(s2,time) = sum_o A2(o,s2,time) O_t(o)
        Lt(:, :, t, :) = reshape(sum(A2n .* reshape(O(:, t, :), [3, 1, 1, N]), 1), [2, 3, 1, N]);

        %% Higher-level variational iterations
        x1 = normalisedSoftmax(spmLog(x1) / erp);                           % x <- softmax(ln x / erp) (erp = 1)
        x2 = normalisedSoftmax(spmLog(x2) / erp);
        S  = min(t + 1, T);                                                 % horizon: V grows by one row per timestep
        Rb = t;                                                             % backward messages only for tau < t
        G  = zeros(1, N); dF = ones(1, N);
        xq1 = reshape(x1(:, 1, :), 2, N); xq2 = reshape(x2(:, 1, :), 3, N);
        for i = 1:Ni
            cond = dF > dFmin | i > 4;                                      % evaluate gradients if dF > exp(-8) or i > 4
            Facc = zeros(1, N);
            for j = 1:S
                if j <= t
                    xq1 = reshape(x1(:, j, :), 2, N);                       % current beliefs about the other factor
                    xq2 = reshape(x2(:, j, :), 3, N);
                end

                % ---- factor 1: sync state (2 states) ----
                sx = reshape(x1(:, j, :), 2, N);                            % Q(s2_tau)
                v  = zeros(2, N); qL = zeros(2, N);
                if j <= t
                    qL = spmLog(reshape(sum(Lt(:, :, j, :) .* reshape(xq2, [1, 3, 1, N]), 2), 2, N)); % ln sum_time L_tau(s2,time) Q(time)
                end
                qx = spmLog(sx);                                            % ln Q(s2_tau)
                if j < 2
                    px = spmLog(D1n);                                       % ln D
                else
                    px = spmLog(matCols(sB1, reshape(x1(:, j - 1, :), 2, N)));  % ln B * Q(s2_{tau-1})
                end
                v = v + px + qL - qx;                                       % v = ln prior + qL - ln Q
                if j < Rb
                    px = spmLog(matCols(rB1, reshape(x1(:, j + 1, :), 2, N)));  % ln B' * Q(s2_{tau+1})
                    v  = v + px + qL - qx;                                  % v += backward message + qL - ln Q
                end
                if j == 1 || j == S
                    Facc = Facc + sum(sx .* (0.5 * v), 1);                  % F += Q' v / 2
                else
                    Facc = Facc + sum(sx .* (0.5 * v - qL / 2), 1);         % F += Q' (v/2 - (Nf-1) qL / Nf), Nf = 2
                end
                v   = v - mean(v, 1);                                       % v <- v - mean(v)
                sxn = normalisedSoftmax(qx + v / tauVB);                    % Q <- softmax(ln Q + v / tau)
                sx(:, cond) = sxn(:, cond);
                x1(:, j, :) = reshape(sx, 2, 1, N);
                xq1 = sx;                                                   % factor 2 uses the updated factor 1 beliefs

                % ---- factor 2: time-in-trial state (3 states) ----
                sx = reshape(x2(:, j, :), 3, N);                            % Q(time_tau)
                v  = zeros(3, N); qL = zeros(3, N);
                if j <= t
                    qL = spmLog(reshape(sum(Lt(:, :, j, :) .* reshape(xq1, [2, 1, 1, N]), 1), 3, N)); % ln sum_s2 L_tau(s2,time) Q(s2)
                end
                qx = spmLog(sx);
                if j < 2
                    px = spmLog(D2n);                                       % ln D (time)
                else
                    px = spmLog(matCols(sB2, reshape(x2(:, j - 1, :), 3, N)));  % ln B_time * Q(time_{tau-1})
                end
                v = v + px + qL - qx;
                if j < Rb
                    px = spmLog(matCols(rB2, reshape(x2(:, j + 1, :), 3, N)));  % ln B_time' * Q(time_{tau+1})
                    v  = v + px + qL - qx;
                end
                if j == 1 || j == S
                    Facc = Facc + sum(sx .* (0.5 * v), 1);
                else
                    Facc = Facc + sum(sx .* (0.5 * v - qL / 2), 1);
                end
                v   = v - mean(v, 1);
                sxn = normalisedSoftmax(qx + v / tauVB);
                sx(:, cond) = sxn(:, cond);
                x2(:, j, :) = reshape(sx, 3, 1, N);
                xq2 = sx;
            end
            F = Facc; F(~cond) = G(~cond);                                  % F = G where no update was made
            if i > 1; dF = F - G; end                                       % dF = F - G
            G = F;
        end
        if t == 2
            Qresp(:, tr, :) = x1(:, 2, :);                                  % xn{1}(16,:,tau=2,t=2): response posterior
        end

        % Bayesian model average over the (single) policy: X(:,1:S) = x(:,1:S)
        X1(:, 1:S, :) = x1(:, 1:S, :);
        X2(:, 1:S, :) = x2(:, 1:S, :);

        % 'U' mode: after each timestep t < T, re-initialise expectations
        if t < T
            x1(:) = 1/2;                                                    % x <- 1/Ns
            x2(:) = 1/3;
        end
    end

    %% Learning (Dirichlet count accumulation) after the trial
    if hasA2learn
        for t = 1:T
            da = reshape(O(:, t, :), [3, 1, 1, N]) .* reshape(X1(:, t, :), [1, 2, 1, N]) ...
                 .* reshape(X2(:, t, :), [1, 1, 3, N]);                     % da = O_t (x) X1_t (x) X2_t
            da = da .* (a2 > 0);                                            % only where prior counts are non-zero
            a2 = a2 .* col4(omega) + da .* col4(etaA);                      % a2 <- omega * a2 + etaA * da
            a2(2, 1, 2, :) = max(a2(2, 1, 2, :), col4(IP2raw));             % clamp, as in spm_MDP_VB_X_HDT
            a2(3, 2, 2, :) = max(a2(3, 2, 2, :), col4(IP2raw));
            a2(3, 1, 2, :) = max(a2(3, 1, 2, :), col4(1 - IP2raw));
            a2(2, 2, 2, :) = max(a2(2, 2, 2, :), col4(1 - IP2raw));
        end
    end
    if hasDlearn
        m1 = d1 > 0;                                                        % i = d > 0
        upd = d1 .* omegaD + reshape(X1(:, 1, :), 2, N) .* etaD;            % d(i) <- omegaD * d(i) + etaD * X_{t=1}(i)
        d1(m1) = upd(m1);
        d1(1, :) = max(d1(1, :), 1 - pSraw);                                % clamp: d(1) >= 1 - pS
        d1(2, :) = max(d1(2, :), pSraw);                                    % clamp: d(2) >= pS
        m2 = d2 > 0;
        upd = d2 .* omegaD + reshape(X2(:, 1, :), 3, N) .* etaD;            % same update applied to the time factor
        d2(m2) = upd(m2);
        d2(1, :) = max(d2(1, :), 1 - pSraw);                                % (SPM clamps every factor with the same bounds)
        d2(2, :) = max(d2(2, :), pSraw);
    end

    if opts.store
        R.X1(:, :, tr, :) = reshape(X1, [2, T, 1, N]);
        R.X2(:, :, tr, :) = reshape(X2, [3, T, 1, N]);
        R.O(:, :, tr, :)  = reshape(O,  [3, T, 1, N]);
        R.A2n_trial(:, :, :, tr, :) = reshape(A2n, [3, 2, 3, 1, N]);
        R.D1n_trial(:, tr, :) = reshape(D1n, [2, 1, N]);
        if hier; R.A1n_trial(:, :, tr, :) = reshape(A1n, [3, 3, 1, N]); end
    end
end

%% Outputs
R.Qresp = Qresp;
if hasA2learn; R.a2 = a2; end
if hasDlearn;  R.d1 = d1; R.d2 = d2; end
if hier;       R.a1 = a1; end
if isfield(trials, 'action') && ~isempty(trials.action)
    idx = sub2ind([2, nT], trials.action(:)', 1:nT);                        % linear index of the chosen response per trial
    Qr  = reshape(Qresp, 2 * nT, N);
    R.L = sum(log(Qr(idx, :) + eps), 1);                                    % L = sum_t log( Q(s2_{tau=2} = response_t) + eps )
end
end

%% ------------------------------------------------------------------------
function y = spmLog(x)
% spm_log: log of array plus a small constant
y = log(x + 1e-16);
end

function y = normalisedSoftmax(x)
% spm_softmax along dim 1: exp(x - max) / sum
x = exp(x - max(x, [], 1));
y = x ./ sum(x, 1);
end

function A = normCols(A)
% spm_norm: normalise over the first dimension; all-zero columns -> uniform
A = A ./ sum(A, 1);
A(isnan(A)) = 1 / size(A, 1);
end

function y = matCols(M, x)
% M * x for every column of x, accumulating in the same order as a naive
% matrix-vector product (M is small and shared across columns)
y = zeros(size(M, 1), size(x, 2));
for k = 1:size(M, 2)
    y = y + M(:, k) .* x(k, :);
end
end

function A = catField(dim, C, k)
% concatenate the k-th cell entry of every element of the cell array C along dim
parts = cellfun(@(c) full(c{k}), C, 'UniformOutput', false);
A = cat(dim, parts{:});
end

function v = getfielddef(s, name)
if isfield(s, name); v = s.(name); else; v = []; end
end

function v = ifempty(v, default)
if isempty(v); v = default; end
end
