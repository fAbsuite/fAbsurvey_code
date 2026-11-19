function poles = pole_selection(method, interval, varargin)
%POLE_SELECTION Prescribed EDS and residual-based adaptive Krylov poles.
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

switch method
    case 'eds-laplace'
        [poles, ~] = stieltjes_poles(interval(1), interval(2), varargin{1});
    case 'eds-cauchy'
        [~, poles] = stieltjes_poles(interval(1), interval(2), varargin{1});
    case 'adaptive'
        poles = adaptive_pole(interval, varargin{1}, varargin{2});
    otherwise
        error('Unknown pole selection method: %s.', method);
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
