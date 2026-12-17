function models = hdt_model_set()
% The 12 models of the manuscript (Table 2), in order.
models = { {'IP2' 'no_learning'};               % 1
           {'IP2' 'etaA'};                      % 2
           {'IP2' 'pS' 'no_learning'};          % 3
           {'IP2' 'pS' 'etaA'};                 % 4
           {'IP2' 'pS' 'etaA' 'etaD'};          % 5
           {'IP1' 'IP2' 'no_learning'};         % 6
           {'IP1' 'IP2'};                       % 7
           {'IP1' 'IP2' 'pS' 'no_learning'};    % 8
           {'IP1' 'IP2' 'pS'};                  % 9
           {'IP1' 'IP2' 'pS' 'etaD'};           % 10
           {'IP1' 'IP2' 'pS' 'etaLower'};       % 11
           {'IP1' 'IP2' 'pS' 'IP1Change'} };    % 12
end
