function [field, opt, name] = hdt_model_options(model)
% Turn a model specification into the parameters to estimate and the model flags.
%
%   [field, opt, name] = hdt_model_options({'IP1' 'IP2' 'pS' 'no_learning'})
%
% field - parameters to estimate ('no_learning' removed)
% opt   - flags read by HDT_model, HDT_invert and spm_MDP_VB_X_HDT
% name  - folder name for results, e.g. 'IP1_IP2_pS_no_learning'

name  = strjoin(model, '_');
field = model(~strcmp(model, 'no_learning'));

opt.is_feedback = 1;                                      % training sessions: feedback at tau = 3
opt.is_hier     = double(any(strcmp(model, 'IP1')));      % two-level model
opt.A_learning  = double(~any(strcmp(model, 'no_learning')));
opt.D_learning  = double(any(strcmp(model, 'etaD')));
if any(strcmp(model, 'IP1Change')); opt.IP1Change = 1; end
end
