function S = prior_predictive(fitsDir, subject, nDraw, seed, fast, models, offset)
% Prior predictive check for one participant (Supplementary Methods, Prior predictive checks).
%
%   S = prior_predictive(fitsDir, subject)
%   S = prior_predictive(fitsDir, subject, nDraw, seed, fast, models, offset)
%
% fitsDir - folder holding <model>/<ID>.out.mat (from fit_models); priors and
%           model template are taken from the fit files
% subject - participant ID (their own trial sequence is used)
% nDraw   - joint prior draws per model (default 100)
% seed    - random seed, scalar or one per model (default 0); draws for model m
%           use rng(seed(m) + offset(m), 'threefry')
% fast    - default 0 (spm_MDP_VB_X_HDT); 1 uses ../fast/hdt_solve_batch
% models  - default hdt_model_set()
% offset  - per-model seed offsets (default 1:numel(models))
%
% S.sweep - one row per (model, parameter, z): one parameter moved along its
%           prior, the others at their prior means (Table B14)
% S.joint - per model, summary statistics of responses simulated under joint
%           prior draws (Table B15)
% S.obs   - the participant's observed statistics
%
% Prior (logit scale):  theta ~ N(m, C),  m = M.pE,  C = M.pC
% Sweep:                theta_k = m_k + z sqrt(C_kk),  z = -2:.5:2
% Response model:       Q_t = Q(s2 = sync | o) at tau = 2;  r_t ~ Bernoulli(Q_t)

if nargin < 3 || isempty(nDraw); nDraw = 100; end
if nargin < 4 || isempty(seed);  seed  = 0;   end
if nargin < 5 || isempty(fast);  fast  = 0;   end
if nargin < 6 || isempty(models); models = hdt_model_set(); end
if nargin < 7 || isempty(offset); offset = 1:numel(models); end
if isscalar(seed); seed = repmat(seed, 1, numel(models)); end
zGrid = -2:0.5:2;

sweepRows = {}; joint = struct([]);
for m = 1:numel(models)
    name = strjoin(models{m}, '_');
    L   = load(fullfile(fitsDir, name, [subject '.out.mat']));
    DCM = L.output{3};
    M   = DCM.M;
    mu  = spm_vec(M.pE);                                  % m
    C   = full(M.pC); if isvector(C); C = diag(C); end    % C
    sd  = sqrt(diag(C));                                  % sqrt(C_kk)
    pn  = fieldnames(M.pE); nP = numel(pn);

    oAll = cell2mat(DCM.U');
    c    = double(oAll(:, 2) == 3);                       % c_t: 1 = sync trial
    r    = double(M.mdp.action(:) == 2);                  % r_t: 1 = 'in sync' response
    day  = M.mdp.block(:);
    first = day == min(day); last = day == max(day);

    % one-at-a-time sweep
    for k = 1:nP
        th = repmat(mu, 1, numel(zGrid));
        th(k, :) = mu(k) + zGrid * sd(k);                 % theta_k = m_k + z sqrt(C_kk)
        R = hdt_forward(M, th, DCM.U, fast);
        acc = c .* R.Qsync + (1 - c) .* (1 - R.Qsync);    % expected accuracy per trial
        for g = 1:numel(zGrid)
            sweepRows(end + 1, :) = {name, pn{k}, zGrid(g), 1/(1 + exp(-th(k, g))), ...
                mean(acc(:, g)), mean(R.Qsync(:, g)), mean(acc(first, g)), mean(acc(last, g)), ...
                R.ip2(1, g), R.ip2(end, g), R.ip1(1, g), R.ip1(end, g), R.dSync(end, g)}; %#ok<AGROW>
        end
    end

    % joint draws
    rng(seed(m) + offset(m), 'threefry');
    th = mu + chol(C + 1e-12 * eye(nP), 'lower') * randn(nP, nDraw);   % theta ~ N(m, C)
    R  = hdt_forward(M, th, DCM.U, fast);
    rs = double(rand(size(R.Qsync)) < R.Qsync);           % r_t ~ Bernoulli(Q_t)
    ok = rs == c;
    joint(m).model    = name; %#ok<AGROW>
    joint(m).acc      = mean(ok, 1);
    joint(m).psync    = mean(rs, 1);
    joint(m).accFirst = mean(ok(first, :), 1);
    joint(m).accLast  = mean(ok(last, :), 1);
    joint(m).dAcc     = joint(m).accLast - joint(m).accFirst;
    joint(m).expAcc   = mean(c .* R.Qsync + (1 - c) .* (1 - R.Qsync), 1);
    joint(m).ip2Start = R.ip2(1, :);   joint(m).ip2End = R.ip2(end, :);
    joint(m).ip1Start = R.ip1(1, :);   joint(m).ip1End = R.ip1(end, :);
end

S.subject = subject;
S.sweep = cell2table(sweepRows, 'VariableNames', {'model', 'param', 'z', 'value', 'expAcc', 'pSync', ...
    'accFirst', 'accLast', 'ip2Start', 'ip2End', 'ip1Start', 'ip1End', 'dEnd'});
S.joint = joint;
S.obs = struct('acc', mean(r == c), 'psync', mean(r), 'accFirst', mean(r(first) == c(first)), ...
    'accLast', mean(r(last) == c(last)));
S.obs.dAcc = S.obs.accLast - S.obs.accFirst;
S.nSessions = numel(unique(day));
end
