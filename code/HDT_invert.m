function DCM = HDT_invert(DCM)
% Variational Laplace inversion of an HDT model for one participant.
%
%   DCM = HDT_invert(DCM)
%
% DCM.MDP   - template from HDT_model, plus fit_options, action (responses), block (session)
% DCM.field - names of the parameters to estimate
% DCM.U     - 1 x nTrials cell of outcome rows [o_tau1 o_tau2 o_tau3]
% DCM.Y     - placeholder (responses are read from DCM.MDP.action)
% DCM.fast  - optional; 1 uses the batched solver in ../fast (near-identical fits; see tests/equivalence_report.md)
%
% Returns DCM.M (model), DCM.Ep (posterior means, logit space), DCM.Cp
% (posterior covariance), DCM.F (free energy, bound on log model evidence).
%
% Adapted from spm_dcm_mdp.m (SPM12, Karl Friston). All parameters are
% estimated on the logit scale: theta = log(p / (1 - p)), p = sigmoid(theta).
% Prior variances (logit scale) are given in Supplementary Table A3.

prior_variance = 2^-1;                                % 0.5 for every parameter except IP1Change

for i = 1:length(DCM.field)
    field = DCM.field{i};
    pE.(field) = log(DCM.MDP.(field)/(1-DCM.MDP.(field) + eps) + eps);   % prior mean: logit of the 0-1 value in DCM.MDP
    if strcmp(field, 'IP1Change')
        pC{i,i} = prior_variance / 5;                 % 0.1: IP1Change is added once per session
    else
        pC{i,i} = prior_variance;
    end
end
pC = spm_cat(pC);

M.L     = @(P,M,U,Y) spm_mdp_L(P,M,U,Y);             % log-likelihood function
M.pE    = pE;                                         % prior means
M.pC    = pC;                                         % prior covariance
M.mdp   = DCM.MDP;                                    % model template

if isfield(DCM, 'fast') && DCM.fast
    M.Lbatch = @(P,M,U,Y) hdt_mdp_L_batch(P,M,U,Y);  % ../fast: all finite-difference evaluations in one call
    [Ep,Cp,F] = spm_nlsi_Newton_batch(M,DCM.U,DCM.Y);
else
    [Ep,Cp,F] = spm_nlsi_Newton(M,DCM.U,DCM.Y);      % SPM12 variational Laplace
end

DCM.M  = M;
DCM.Ep = Ep;
DCM.Cp = Cp;
DCM.F  = F;
end


function L = spm_mdp_L(P,M,U,Y) %#ok<INUSD>
% Log-likelihood of the participant's responses:
%   L = sum_trials log Q(s2 at tau = 2 = response), read at t = 2 after the
%   16th variational iteration (MDP.xn{1}(16, response, 2, 2)), i.e. before feedback.

if ~isstruct(P); P = spm_unvec(P,M.pE); end

mdp   = M.mdp;
field = fieldnames(M.pE);
for i = 1:length(field)
    mdp.(field{i}) = 1/(1+exp(-P.(field{i})));       % p = sigmoid(theta)
end

MDP = hdt_mdp_array(mdp, U);                         % one MDP per trial
MDP = spm_MDP_VB_X_HDT(MDP);

L = 0;
for t = 1:mdp.N_trials
    L = L + log(MDP(t).xn{1,1}(16, MDP(t).action, 2, 2) + eps);   % log Q(s2 = response) at tau = 2, t = 2
end
end
