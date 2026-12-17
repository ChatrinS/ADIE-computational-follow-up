function mdp = HDT_model(P, opt)
% Generative model (POMDP) of the heartbeat discrimination task (HDT).
%
%   mdp = HDT_model(P, opt)
%
% P   - parameter values on the 0-1 scale: IP1, IP2, pS, etaA, etaD, omega,
%       and where estimated etaLower, IP1Change
% opt - model structure flags:
%       is_hier     1: two-level model (afferent signal precision IP1)
%       A_learning  1: Dirichlet learning of the higher-level likelihood a2
%       D_learning  1: Dirichlet learning of the prior bias d (etaD)
%       is_feedback 1: feedback observation at tau = 3 (training sessions)
%       IP1Change   1: session-wise increase in IP1 (applied in hdt_mdp_array and hdt_solve_batch)
%
% Symbols as in Supplementary Tables A1-A2. The second higher-level factor is
% time in trial (tau = 1-3); it picks which slice of A2 applies.

c_A2 = 50;     % prior count strength of a2 at tau = 2: a2 = c_A2 * [IP2 1-IP2; 1-IP2 IP2]
c_D  = 5;      % prior count strength of d: d = c_D * [1 - pS; pS]

%% Level 1: afferent signal (hierarchical models only)
if opt.is_hier

    D{1} = [1 1 1]';                                  % D1: flat prior over s1 {start, async, sync}

    A{1} = eye(3);                                    % generative process: o = s1

    a{1} = [1 0          0;                           % a1: P(o | s1), columns s1, rows o
            0 P.IP1      1 - P.IP1;                   % IP1 = afferent signal precision
            0 1 - P.IP1  P.IP1];

    if isfield(P, 'etaLower')
        a{1} = a{1} * 50;                             % Model 11: a1 = 50 * [...], learned with etaLower
    end                                               % Models 6-10, 12: a1 = [...], frozen below

    B{1} = eye(3);                                    % s1 does not change within the lower-level 'trial'

    mdp_1.T = 1;                                      % one timestep per lower-level trial
    mdp_1.A = A;
    mdp_1.B = B;
    mdp_1.D = D;
    mdp_1.erp = 1;
    mdp_1.Aname = {'Stimulus'};
    mdp_1.Bname = {'Stimulus'};
    mdp_1.a = a;

    clear a A B D

    MDP_1 = spm_MDP_check(mdp_1);

    % No lower-level learning: switch off learning and forgetting of a1 so IP1
    % stays fixed (solver defaults are etaLower = 1, omegaLower = .99)
    if ~isfield(P, 'etaLower')
        MDP_1.etaLower   = 0;                         % a1 <- omegaLower * a1 + 0 * da
        MDP_1.omegaLower = 1;                         % no forgetting of a1
    end

    clear mdp_1
end

%% Level 2: synchrony judgement
if opt.D_learning
    D{1} = [1-0.5 0.5]';                              % generative process: no bias
    D{2} = [1 0 0]';                                  % trials start at tau = 1

    d{1} = [1-P.pS P.pS]' * c_D;                      % d = c_D * [1 - pS; pS], learned with etaD
    d{2} = D{2} * 1000;                               % time factor is learned along with d{1} (no freeze), so large counts keep
                                                      % it stable; needed because the pS clamp leaks into d{2}(2)
else
    D{1} = [1-P.pS P.pS]';                            % D = [1 - pS; pS]: prior bias towards 'sync'
    D{2} = [1 0 0]';
end

Nf = numel(D);
for f = 1:Nf
    Ns(f) = numel(D{f});                              %#ok<AGROW> number of states per factor (2, 3)
end
No = 3;                                               % outcomes {start, async, sync}

A{1} = zeros([No, Ns]);                               % A2: 3 outcomes x 2 states x 3 timepoints

A{1}(:,:,1) = [1 1;                                   % tau = 1: 'start' regardless of state
               0 0;
               0 0];

A{1}(:,:,2) = [0 0;                                   % tau = 2: replaced by the IP2 mapping below
               1 0;
               0 1];

if opt.is_feedback
    A{1}(:,:,3) = [0 0;                               % tau = 3: feedback, perfectly precise
                   1 0;
                   0 1];
else
    A{1}(:,:,3) = [1 1;                               % no feedback (assessment sessions): 'start'
                   0 0;
                   0 0];
end

A{1} = double(A{1});

if opt.A_learning
    a{1} = A{1};                                      % tau = 1, 3: one non-zero count per column, so learning can't change these

    a{1}(:,:,2) = [0          0;                      % a2 at tau = 2, columns s2 {async, sync}
                   P.IP2      1 - P.IP2;              % IP2 = initial precision weighting
                   1 - P.IP2  P.IP2];

    a{1}(:,:,2) = a{1}(:,:,2) * c_A2;                 % a2 = c_A2 * [...]
else
    A{1}(:,:,2) = [0          0;                      % no learning: A2 at tau = 2 fixed at IP2
                   P.IP2      1 - P.IP2;
                   1 - P.IP2  P.IP2];
end

B{1} = [1 0;                                          % B: s2 is stable within a trial
        0 1];

B{2} = [0 0 0;                                        % time in trial advances 1 -> 2 -> 3
        1 0 0;
        0 1 1];

T = 3;                                                % timepoints per trial
C{1} = zeros(No, T);                                  % no outcome preferences

%% MDP structure
if opt.is_hier
    mdp.MDP  = MDP_1;                                 % lower level
    mdp.link = 1;                                     % lower-level states s1 = higher-level outcomes
end

mdp.T = T;
mdp.A = A;
mdp.B = B;
mdp.C = C;
mdp.D = D;

if isfield(P, 'IP1'); mdp.IP1 = P.IP1; end
mdp.IP2 = P.IP2;                                      % also used as the floor for forgetting

if opt.A_learning
    mdp.a    = a;
    mdp.etaA = P.etaA;                                % a2 <- omega * a2 + etaA * da (etaA = 1 in hierarchical models)
end

mdp.omega = P.omega;                                  % forgetting rate for a2 (.95 per timestep); omegaD = .90 set in the solver

mdp.pS = P.pS;                                        % also used as the floor for forgetting

if opt.D_learning
    mdp.d    = d;
    mdp.etaD = P.etaD;                                % d <- omegaD * d + etaD * Q(s2 at tau = 1)
end

if isfield(P, 'IP1Change'); mdp.IP1Change = P.IP1Change; end   % IP1_session = IP1 + (session - 1) * IP1Change

if isfield(P, 'etaLower')
    mdp.etaLower     = P.etaLower;
    mdp.MDP.etaLower = P.etaLower;                    % a1 <- omegaLower * a1 + etaLower * da (omegaLower = .99)
end

label.factor{1}   = 'Sync (State)';   label.name{1}    = {'out of sync', 'in sync'};
label.factor{2}   = 'Time (State)';   label.name{2}    = {'T1', 'T2', 'T3'};
label.modality{1} = 'Sync (Outcome)'; label.outcome{1} = {'start', 'out of sync', 'in sync'};
mdp.label = label;

mdp.erp = 1;

mdp = spm_MDP_check(mdp);
end
