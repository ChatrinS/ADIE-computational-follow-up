function T = parameter_recovery(generating, fitsDir, recovDir, outFile, fast)
% Parameter recovery (Supplementary Table B18): first-order estimates
% (empirical data) against second-order estimates (data simulated from the
% first-order estimates and refitted with the same model).
%
%   T = parameter_recovery()                  % Model 11, as reported
%   T = parameter_recovery(generating, fitsDir, recovDir, outFile, fast)
%
% generating - index into hdt_model_set (default 11)
% fitsDir    - fits to the empirical data (default ../results/model_fits)
% recovDir   - fits to the synthetic data, from identifiability.m
%              (default ../results/identifiability/<model>/model_fits)
% outFile    - default ../results/identifiability/<model>/parameter_recovery.csv;
%              the estimates are also written to first_order/ and second_order/params.csv
%
% Precisions are rectified, rect(x) = .5 + |x - .5|, and dIP2 = rect(IP2_end) - rect(IP2). For each quantity:
% r = Pearson correlation, bias = mean(y - x), RMSE = sqrt(mean((y - x)^2)),
% x = first-order, y = second-order estimate.

codeDir = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(generating); generating = 11; end
models = hdt_model_set();
name = strjoin(models{generating}, '_');
base = fullfile(codeDir, '..', 'results', 'identifiability', name);
if nargin < 2 || isempty(fitsDir);  fitsDir  = fullfile(codeDir, '..', 'results', 'model_fits'); end
if nargin < 3 || isempty(recovDir); recovDir = fullfile(base, 'model_fits'); end
if nargin < 4 || isempty(outFile);  outFile  = fullfile(base, 'parameter_recovery.csv'); end
if nargin < 5; fast = 0; end

G = collect_model_outputs(fullfile(fitsDir, name),  '', fullfile(base, 'first_order'),  false, fast);   % first-order
R = collect_model_outputs(fullfile(recovDir, name), '', fullfile(base, 'second_order'), false, fast);   % second-order
[~, ig, ir] = intersect(G.Participant, R.Participant);
G = G(ig, :); R = R(ir, :);

rect = @(x) 0.5 + abs(x - 0.5);
q = {};
if ismember('IP1', G.Properties.VariableNames); q(end + 1, :) = {'IP1', rect(G.IP1_prec), rect(R.IP1_prec)}; end
if ismember('pS',  G.Properties.VariableNames); q(end + 1, :) = {'pS',  G.pS, R.pS}; end
q(end + 1, :) = {'IP2', rect(G.IP2_prec), rect(R.IP2_prec)};
q(end + 1, :) = {'dIP2', rect(G.IP2_end) - rect(G.IP2_prec), rect(R.IP2_end) - rect(R.IP2_prec)};
for v = {'etaLower', 'etaD', 'etaA', 'IP1Change'}
    if ismember(v{1}, G.Properties.VariableNames); q(end + 1, :) = {v{1}, G.(v{1}), R.(v{1})}; end %#ok<AGROW>
end
rows = cell(size(q, 1), 5);
for k = 1:size(q, 1)
    x = q{k, 2}; y = q{k, 3};
    rows(k, :) = {q{k, 1}, numel(x), corr(x, y), mean(y - x), sqrt(mean((y - x).^2))};
end
T = cell2table(rows, 'VariableNames', {'quantity', 'n', 'r', 'bias', 'rmse'});
writetable(T, outFile);
disp(T);
end
