function run_equivalence_tests()
% Run every stage of test_equivalence and write tests/output/*.csv.
% With a pool of ~20 workers this takes several hours (SPM fits).
stages = {'forward', 'simulate', 'regression', 'fit', 'identifiability'};
for k = 1:numel(stages)
    fprintf('\n=== %s (%s) ===\n', stages{k}, datestr(now));
    test_equivalence(stages{k});
end
end
