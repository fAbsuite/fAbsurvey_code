function poles = pole_selection(method, interval, varargin)
%POLE_SELECTION Prescribed EDS, residual-based adaptive, and RKFIT poles.
%   pole_selection('eds-laplace',[a,z],count) and
%   pole_selection('eds-cauchy',[a,z],count) return prescribed nested
%   equidistributed Zolotarev sequences for the indicated function classes.
%
%   pole_selection('adaptive',[a,z],ritzValues,usedPoles) returns one new
%   negative pole using the residual criterion in Section 6.3.2.
%   Selection uses the current Ritz values and previously used poles.
%   Example:
%     choose = @(theta,used) pole_selection('adaptive',[a,z],theta,used);
%     [y,Y,poles] = rational_krylov_action(f,A,b,choose,m);
%
%   pole_selection('rkfit-fixed',[a,z],f,count,options) runs RKFIT once
%   for count poles and returns them as a row vector ordered greedily, so
%   that every prefix is a good pole set for its own dimension. Use it
%   with the history output of rational_krylov_action:
%     xi = pole_selection('rkfit-fixed',[a,z],f,m-1);
%     [~,Y] = rational_krylov_action(f,A,b,xi);
%
%   pole_selection('rkfit',[a,z],f,count,options) runs RKFIT separately
%   for every number of poles j = 1,...,count, warm-starting each fit from
%   the previous poles plus one pole at infinity. It returns a 1-by-count
%   cell array whose entry j holds j poles (subspace dimension j+1):
%     sets = pole_selection('rkfit',[a,z],f,m-1);
%     y = rational_krylov_action(f,A,b,sets{m-1});
%
%   Both RKFIT methods fit f on a surrogate: a diagonal matrix with
%   options.surrogateSize nodes on [a,z] (log-spaced by default) and
%   equal spectral weights, as in Section 6.2 of Berljafa--Guettel.
%   f must accept a column vector. Optional fields of options:
%     surrogateSize   number of surrogate nodes (default 400)
%     nodeSpacing     'log' (default) or 'linear'
%     initialPoles    starting poles for 'rkfit-fixed' (default all Inf)
%     excludedInterval  real interval kept free of poles (default [a,z];
%                     set it to [] to allow poles on the spectrum)
%     maxIterations, tolerance, infinityCutoff, verbose: see rkfit_poles.
%   The RKFIT iteration itself is in rkfit_poles.m.
%
%   References:
%   S. Massei and L. Robol, Rational Krylov for Stieltjes matrix functions:
%      Convergence and pole selection, BIT, 61 (2021), pp. 237-273.
%   V. Druskin, C. Lieberman, and M. Zaslavsky, On adaptive choice of
%      shifts in rational Krylov subspace reduction of evolutionary
%      problems, SIAM J. Sci. Comput., 32 (2010), pp. 2485-2496.
%   M. Berljafa and S. Guettel, The RKFIT algorithm for nonlinear rational
%      approximation, SIAM J. Sci. Comput., 39 (2017), pp. A2049-A2071.
%   K. Bergermann, M. Fasi, S. Gaudreault, X. Liu, K. Lund, S. Pozza, and
%      M. Schweitzer, Computing the action of matrix functions, preprint,
%      Section 6.3.3.

switch method
    case 'eds-laplace'
        [poles, ~] = stieltjes_poles(interval(1), interval(2), varargin{1});
    case 'eds-cauchy'
        [~, poles] = stieltjes_poles(interval(1), interval(2), varargin{1});
    case 'adaptive'
        poles = adaptive_pole(interval, varargin{1}, varargin{2});
    case 'rkfit-fixed'
        poles = rkfit_fixed_poles(interval, varargin{:});
    case 'rkfit'
        poles = rkfit_pole_sets(interval, varargin{:});
    otherwise
        error('Unknown pole selection method: %s.', method);
end
end

function poles = rkfit_fixed_poles(interval, f, count, options)
% One RKFIT fit with count poles, then a greedy ordering of the result.
% RKFIT optimizes the pole set only for the final dimension count+1; the
% Krylov space at an intermediate dimension depends on which poles come
% first. The greedy ordering adds, at each step, the real pole or
% complex-conjugate pair that most reduces the surrogate misfit.

if nargin < 4
    options = struct();
end
if count == 0
    poles = zeros(1, 0);
    return
end
if interval(1) == interval(2)
    poles = -interval(1) * ones(1, count);
    return
end
[F, A, b, nodes, values, options] = rkfit_surrogate(interval, f, options);
initialPoles = get_option(options, 'initialPoles', Inf(1, count));
assert(numel(initialPoles) == count, 'Supply one initial pole per pole.');

fitted = rkfit_poles(F, A, b, initialPoles, options);
poles = greedy_pole_order(fitted, nodes, values, b);
end

function poleSets = rkfit_pole_sets(interval, f, count, options)
% A separate RKFIT fit for every number of poles, warm-started.

if nargin < 4
    options = struct();
end
poleSets = cell(1, count);
if interval(1) == interval(2)
    for j = 1:count
        poleSets{j} = -interval(1) * ones(1, j);
    end
    return
end
[F, A, b, ~, ~, options] = rkfit_surrogate(interval, f, options);
poles = zeros(1, 0);
for j = 1:count
    poles = rkfit_poles(F, A, b, [poles, Inf], options);
    poleSets{j} = poles;
end
end

function [F, A, b, nodes, values, options] = rkfit_surrogate(interval, f, options)
% Diagonal surrogate of the spectral interval with equal weights.
a = interval(1);
z = interval(2);
assert(0 < a && a < z, 'Supply positive ordered spectral bounds.');
surrogateSize = get_option(options, 'surrogateSize', 400);
switch get_option(options, 'nodeSpacing', 'log')
    case 'log'
        nodes = logspace(log10(a), log10(z), surrogateSize).';
    case 'linear'
        nodes = linspace(a, z, surrogateSize).';
    otherwise
        error('Unknown node spacing.');
end
values = f(nodes);
values = values(:);
if ~isfield(options, 'excludedInterval')
    options.excludedInterval = interval;
end
A = spdiags(nodes, 0, surrogateSize, surrogateSize);
F = spdiags(values, 0, surrogateSize, surrogateSize);
b = ones(surrogateSize, 1) / sqrt(surrogateSize);
end

function ordered = greedy_pole_order(poles, nodes, values, weights)
% Order poles so that each prefix gives a small surrogate misfit.
% Complex-conjugate pairs are kept together, so every even-length prefix
% of paired poles spans a real-closed space.

units = pole_units(poles);
target = values .* weights;
V = weights / norm(weights);
ordered = zeros(1, 0);
while ~isempty(units)
    bestMisfit = Inf;
    for u = 1:numel(units)
        candidate = extend_basis(V, units{u}, nodes);
        misfit = norm(target - candidate * (candidate' * target));
        if misfit < bestMisfit
            bestMisfit = misfit;
            bestUnit = u;
            bestBasis = candidate;
        end
    end
    ordered = [ordered, units{bestUnit}]; %#ok<AGROW>
    V = bestBasis;
    units(bestUnit) = [];
end
end

function units = pole_units(poles)
% Split poles into real/infinite singletons and conjugate pairs.
poles = poles(:).';
isComplex = isfinite(poles) & abs(imag(poles)) > 1e-12 * abs(poles);
units = num2cell(poles(~isComplex));
upper = poles(isComplex & imag(poles) > 0);
lower = poles(isComplex & imag(poles) < 0);
for p = upper
    if isempty(lower)
        units{end + 1} = p; %#ok<AGROW>
        continue
    end
    [~, partner] = min(abs(lower - conj(p)));
    units{end + 1} = [p, lower(partner)]; %#ok<AGROW>
    lower(partner) = [];
end
for p = lower
    units{end + 1} = p; %#ok<AGROW>
end
end

function V = extend_basis(V, newPoles, nodes)
% Rational Arnoldi steps for a diagonal matrix, continuing from the last
% basis vector. Directions lost to breakdown are skipped.
for pole = newPoles
    if isinf(pole)
        w = nodes .* V(:, end);
    else
        w = V(:, end) ./ (nodes - pole);
    end
    originalNorm = norm(w);
    for pass = 1:2
        w = w - V * (V' * w);
    end
    if norm(w) > 20 * eps * originalNorm
        V = [V, w / norm(w)]; %#ok<AGROW>
    end
end
end

function value = get_option(options, name, default)
if isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
else
    value = default;
end
end

function pole = adaptive_pole(interval, ritzValues, usedPoles)
% Initialize with -a and -z, then maximize the reciprocal residual factor
% on [-z,-a], as in Section 6.3.2 and Druskin--Lieberman--Zaslavsky (2010).
% The current space starts with b: at dimension m it has m Ritz values
% and m-1 finite poles (the initial b corresponds to a pole at infinity).
% Thus r_m(x)=prod_i(x-theta_i)/prod_j(x-xi_j).

a = interval(1);
z = interval(2);
assert(0 < a && a <= z, 'Supply positive ordered spectral bounds.');
if isempty(usedPoles) || a == z
    pole = -a;
    return
elseif isscalar(usedPoles)
    pole = -z;
    return
end

% Previous poles are zeros of 1/r_m. Search each interval between them.
% Logarithmic coordinates resolve a wide range of positive magnitudes.
finitePoles = usedPoles(isfinite(usedPoles));
breaks = unique(sort([a; -finitePoles(:); z]));
options = optimset('TolX', 1e-10, 'Display', 'off');
bestScore = -Inf;
for segment = 1:numel(breaks)-1
    objective = @(u) -log_residual_factor(-exp(u), ritzValues, finitePoles);
    [logMagnitude, negativeScore] = fminbnd(objective, ...
        log(breaks(segment)), log(breaks(segment + 1)), options);
    if -negativeScore > bestScore
        bestScore = -negativeScore;
        pole = -exp(logMagnitude);
    end
end
end

function score = log_residual_factor(x, ritzValues, usedPoles)
% log|1/r_m(x)| avoids overflowing products of distances.
score = sum(log(abs(x(:) - usedPoles(:).')), 2) ...
    - sum(log(abs(x(:) - ritzValues(:).')), 2);
end

function [laplacePoles, cauchyPoles] = stieltjes_poles(a, z, count)
%STIELTJES_POLES Nested Laplace- and Cauchy-Stieltjes pole sequences.
%   [L,C] = stieltjes_poles(a,z,count) returns count poles for a positive
%   spectral interval [a,z]. L is for Laplace-Stieltjes functions; C is
%   for Cauchy-Stieltjes functions, whose first pole is zero.
%
% Massei--Robol, "Rational Krylov for Stieltjes matrix functions",
% Section 3.5, Corollaries 3.16 and 3.18: https://arxiv.org/abs/1908.02032
%
% The fractional parts of j/sqrt(2) are equidistributed in [0,1]. Mapping
% them through the inverse elliptic distribution gives a nested sequence
% with the asymptotic Zolotarev convergence rate. It is not the finite-m
% optimal set, which would change all poles whenever m changes.

if a == z
    % A scalar multiple of the identity is already exact in dimension one.
    laplacePoles = -a * ones(1, count);
    cauchyPoles = zeros(1, count);
    return
end

parameters = mod((0:count-1) / sqrt(2), 1);

% Laplace-Stieltjes: symmetric Zolotarev problem on [a,z] and [-z,-a].
% If k^2=1-(a/z)^2, the inverse distribution is a/dn(K(k^2)*s,k^2).
ellipticParameter = 1 - (a / z)^2;
[~, ~, dn] = ellipj(ellipke(ellipticParameter) * parameters, ellipticParameter);
laplacePoles = -a ./ dn;

% Cauchy-Stieltjes: first map [a,z] and [-Inf,0] to symmetric intervals.
% Delta=sqrt(z*(z-a)); alpha=(z-Delta)/(z+Delta). The expression for
% alpha below avoids subtracting two nearly equal numbers.
delta = sqrt(z * (z - a));
alpha = a * z / (z + delta)^2;
ellipticParameter = 1 - alpha^2;
[~, ~, dn] = ellipj(ellipke(ellipticParameter) * parameters, ellipticParameter);
symmetricPoles = -alpha ./ dn;

% Invert T(x)=(Delta+x-z)/(Delta-x+z). The first pole is exactly zero.
cauchyPoles = (z + delta) * (symmetricPoles + alpha) ./ (1 + symmetricPoles);
if count > 0
    cauchyPoles(1) = 0;
end
end
