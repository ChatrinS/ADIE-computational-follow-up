function MDP = hdt_mdp_array(mdp, U)
% One MDP per trial, ready for spm_MDP_VB_X_HDT (trials are solved in sequence,
% with Dirichlet counts carried from one trial to the next).
%
%   MDP = hdt_mdp_array(mdp, U)
%
% mdp - template carrying parameter values (0-1 scale), fit_options, action, block, N_trials
% U   - 1 x nTrials cell of outcome rows [o_tau1 o_tau2 o_tau3]

mdp_temp = HDT_model(mdp, mdp.fit_options);
mdp_temp.fit_options = mdp.fit_options;               % read by spm_MDP_VB_X_HDT (IP1Change)
mdp_temp.block = mdp.block;

nT = mdp.N_trials;
[MDP(1:nT)] = deal(mdp_temp);

for t = 1:nT
    MDP(t).o      = U{t};                             % outcomes o_tau, tau = 1..3
    MDP(t).u      = [1; 1];                           % single policy
    MDP(t).action = mdp.action(t);                    % response: 1 = 'out of sync', 2 = 'in sync'
    MDP(t).block  = mdp.block(t);                     % session
end

% Model 12: afferent precision prescribed per session and held fixed within it
%   IP1_session = IP1 + (session - 1) * IP1Change, capped at 1
%   a1_session  = [1 0 0; 0 IP1_s 1-IP1_s; 0 1-IP1_s IP1_s], re-imposed every trial
if isfield(mdp.fit_options, 'IP1Change') && mdp.fit_options.IP1Change == 1
    for t = 1:nT
        precision = mdp.IP1 + (MDP(t).block - 1) * mdp.IP1Change;
        precision = min(precision, 1);
        MDP(t).MDP.a{1,1} = [1 0             0;
                             0 precision     1 - precision;
                             0 1 - precision precision];
    end
end
end
