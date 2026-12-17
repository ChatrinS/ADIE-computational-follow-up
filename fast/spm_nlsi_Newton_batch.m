function [Ep, Cp, F] = spm_nlsi_Newton_batch(M, U, Y)
% Variational Laplace (spm_nlsi_Newton) with batched finite differences.
%
%   [Ep, Cp, F] = spm_nlsi_Newton_batch(M, U, Y)
%
% Same as spm_nlsi_Newton (SPM12), but all the finite-difference likelihood
% evaluations for one iteration are done in one call to M.Lbatch (one
% log-likelihood per column of Pmat). No plots.
%
% Expects M.pE (prior means), M.pC (prior covariance), M.Lbatch, and
% optionally M.P (initial parameters), M.Nmax, M.noprint.
%
% ------------------------------------------------------------------------
% Equations (as in spm_nlsi_Newton)
%   p      = V' (theta - pE)                       parameters in eigen-space of pC
%   dfdp   = (f(p + dx e_i) - f(p)) / dx            gradient of log-likelihood
%   dfdpp  = (dfdp_j(p + dx e_i) - dfdp_j(p)) / dx  curvature (negative part kept)
%   Cp     = inv(ipC - dfdpp)                       conditional covariance
%   F      = f - p' ipC p / 2 + logdet(ipC Cp) / 2  free energy (log evidence bound)
%   dFdp   = dfdp - ipC p,  dFdpp = dfdpp - ipC     gradient / curvature of F
%   dp     = spm_dx(dFdpp, dFdp, {v})               regularised Newton step
% ------------------------------------------------------------------------

try, M.noprint; catch, M.noprint = 0;   end
try, M.Nmax;    catch, M.Nmax    = 128; end
try, M.dFtol;   catch, M.dFtol   = 1e-1; end   % convergence tolerance on predicted dF (SPM default 0.1)
Lb = M.Lbatch;

% initial parameters
try
    M.P;
catch
    M.P = M.pE;
end

% prior moments
pE = M.pE;
try
    pC = M.pC;
catch
    np = spm_length(M.pE);
    pC = speye(np, np) * exp(16);
end
if isstruct(pC)
    pC = spm_diag(spm_vec(pC));
end

% dimension reduction of parameter space
V   = spm_svd(pC, 0);                                   % eigenvectors of prior covariance
pC  = V' * pC * V;
ipC = inv(pC);                                          % prior precision

% initialise conditional density
p  = V' * (spm_vec(M.P) - spm_vec(M.pE));               % p = V' (theta - pE)
Ep = spm_unvec(spm_vec(pE) + V * p, pE);

% finite-difference design (same as spm_diff)
dx  = exp(-8);                                          % finite-difference step
np  = size(V, 2);
nEval = 1 + np + np^2;                                  % f(x0), f(x0 + dx e_i), f(x0 + dx e_i + dx e_j)

criterion = [0 0 0 0];
C.F = -Inf;                                             % free energy
v   = -4;                                               % log ascent rate
G   = zeros(1, M.Nmax);
for k = 1:M.Nmax

    tStart = tic;

    % evaluation points
    x0 = spm_vec(Ep);
    X  = zeros(numel(x0), nEval);
    X(:, 1) = x0;                                       % x0
    for i = 1:np
        X(:, 1 + i) = x0 + V(:, i) * dx;                % x0 + dx e_i
    end
    c = 1 + np;
    for i = 1:np
        xi = x0 + V(:, i) * dx;
        for j = 1:np
            c = c + 1;
            X(:, c) = xi + V(:, j) * dx;                % (x0 + dx e_i) + dx e_j
        end
    end

    % one batched evaluation of the log-likelihood
    f   = Lb(X, M, U, Y);
    f0  = f(1);                                         % f(x0)
    fi  = f(2:1 + np);                                  % f(x0 + dx e_i), i = 1..np
    fij = reshape(f(2 + np:end), np, np)';              % fij(i,j) = f(x0 + dx e_i + dx e_j)

    % gradient and curvature (same arithmetic as spm_diff)
    dfdp  = zeros(np, 1);
    dfdpp = zeros(np, np);
    for i = 1:np
        dfdp(i) = (fi(i) - f0) / dx;                    % dfdp_i = (f(x0 + dx e_i) - f(x0)) / dx
    end
    for i = 1:np
        for j = 1:np
            dfdp_at_xi = (fij(i, j) - fi(i)) / dx;      % dfdp_j evaluated at x0 + dx e_i
            dfdpp(i, j) = (dfdp_at_xi - dfdp(j)) / dx;  % (dfdp_j(x_i) - dfdp_j(x0)) / dx
        end
    end
    f = f0;

    % ensure prior bounds on curvature
    [E, D] = eig(dfdpp);
    D      = diag(D);
    dfdpp  = E * diag(D .* (D < 0)) * E';               % keep negative-definite part

    % conditional covariance
    Cp = inv(ipC - dfdpp);                              % Cp = inv(ipC - dfdpp)

    % free energy: F(p) = log evidence - divergence
    F    = f - p' * ipC * p / 2 + spm_logdet(ipC * Cp) / 2;
    G(k) = F;

    if k > 1
        if ~M.noprint
            fprintf(' actual: %.3e (%.2f sec)\n', full(F - C.F), toc(tStart))
        end
    else
        F0 = F;
    end

    % if F has increased, update gradients and curvatures for E-step
    if F > C.F || k < 8
        C.p  = p;
        C.F  = F;
        C.Cp = Cp;
        dFdp  = dfdp - ipC * p;                         % dF/dp   = dfdp - ipC p
        dFdpp = dfdpp - ipC;                            % d2F/dp2 = dfdpp - ipC
        v   = min(v + 1/2, 4);                          % decrease regularisation
        str = 'EM:(+)';
    else
        p   = C.p;                                      % reset expansion point
        v   = min(v - 2, -4);                           % increase regularisation
        str = 'EM:(-)';
    end

    % E-step: regularised Newton update
    dp = spm_dx(dFdpp, dFdp, {v});                      % dp = spm_dx(dFdpp, dFdp, {v})
    p  = p + dp;
    Ep = spm_unvec(spm_vec(pE) + V * p, pE);           % theta = pE + V p

    % convergence
    dF = dFdp' * dp;                                    % predicted change in F
    if ~M.noprint
        fprintf('%-6s: %i %6s %-6.3e %6s %.3e ', str, k, 'F:', full(C.F - F0), 'dF predicted:', full(dF))
    end
    criterion = [(dF < M.dFtol) criterion(1:end - 1)];
    if all(criterion)
        if ~M.noprint
            fprintf(' convergence\n')
        end
        break
    end
end

Ep = spm_unvec(spm_vec(pE) + V * C.p, pE);
Cp = V * C.Cp * V';
F  = C.F;
end
