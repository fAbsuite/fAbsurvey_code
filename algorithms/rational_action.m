function y = rational_action(method, A, b, varargin)
%RATIONAL_ACTION Prescribed rational matrix-function approximations.
%   y = rational_action('gauss-jacobi',A,b,N,tau) approximates A^(-1/2)*b
%   with N nodes and substitution scale tau.
%   y = rational_action('sinc',A,b,q) uses 2*q+1 nodes, q>=1.
%   y = rational_action('zolotarev',A,b,N,[a,z]) uses N poles and positive
%   spectral endpoints.
%   y = rational_action('bura',A,b,N,a) uses the type-(N,N) best uniform
%   approximation to sqrt(t) on [0,1], with 0<a<=lambda_min(A).
%   These methods assume Hermitian positive definite A.
%
%   y = rational_action('partial-fractions',A,b,shifts,weights) evaluates
%   sum_j weights(j)*(A+shifts(j)*I)^(-1)*b for any invertible shifted
%   systems. The actual poles are -shifts. All constructions and the shared
%   shifted-solve evaluation are implemented in this file.
%
%   References:
%   L. Aceto and P. Novati, Rational approximations to fractional powers
%      of self-adjoint positive operators, Numer. Math., 143 (2019),
%      pp. 1-16.
%   A. Bonito, W. Lei, and J. E. Pasciak, On sinc quadrature approximations
%      of fractional powers of regularly accretive operators, J. Numer.
%      Math., 27 (2019), pp. 57-68.
%   T.-W. Chiu, T.-H. Hsieh, C.-H. Huang, and T.-R. Huang, Note on the
%      Zolotarev optimal rational approximation for the overlap Dirac
%      operator, Phys. Rev. D, 66 (2002), 114502. See also
%      arXiv:hep-lat/0206007.
%   S. Harizanov, R. D. Lazarov, S. Margenov, and P. Marinov, The Best
%      Uniform Rational Approximation: Applications to Solving Equations
%      Involving Fractional powers of Elliptic Operators, arXiv:1910.13865.
%   C. Hofreither, An algorithm for best rational approximation based on
%      barycentric rational interpolation, doi:10.1007/s11075-020-01042-0.
%   K. Bergermann, M. Fasi, S. Gaudreault, X. Liu, K. Lund, S. Pozza, and
%      M. Schweitzer, Computing the action of matrix functions, preprint,
%      Section 4.2.3.

switch method
    case 'gauss-jacobi'
        y = gauss_jacobi_invsqrt(A, b, varargin{:});
    case 'sinc'
        y = sinc_invsqrt(A, b, varargin{:});
    case 'zolotarev'
        y = zolotarev_invsqrt(A, b, varargin{:});
    case 'bura'
        y = bura_invsqrt(A, b, varargin{:});
    case 'partial-fractions'
        y = partial_fraction_action(A, b, varargin{:});
    otherwise
        error('Unknown prescribed rational method: %s.', method);
end
end

function y = gauss_jacobi_invsqrt(A, b, numberOfNodes, tau)
%GAUSS_JACOBI_INVSQRT Gauss-Jacobi approximation to A^(-1/2)*b.
%   y = gauss_jacobi_invsqrt(A,b,N,tau) uses N shifted solves. A is
%   Hermitian positive definite; tau>0 scales the Stieltjes substitution.

[shifts, weights] = gauss_jacobi_rule(numberOfNodes, tau);
y = partial_fraction_action(A, b, shifts, weights);
end

function [shifts, weights] = gauss_jacobi_rule(numberOfNodes, tau)
% In the Stieltjes integral, set s=tau*(1-u)/(1+u). Then
%
% x^(-1/2) = (2*sqrt(tau)/pi) * integral_{-1}^1
%   1 / (sqrt(1-u^2) * (x*(1+u) + tau*(1-u))) du.
%
% Thus the Jacobi weight is (1-u)^(-1/2)*(1+u)^(-1/2).
% Its Gaussian rule is Gauss-Chebyshev: nodes cos((j-1/2)*pi/N)
% and quadrature weights pi/N. Rewriting each denominator as
% (1+u_j)*(x+shift_j) gives the partial-fraction weights below.

indices = 1:numberOfNodes;
nodes = cos((indices - 0.5) * pi / numberOfNodes);
quadratureWeights = (pi / numberOfNodes) * ones(size(nodes));

shifts = tau * (1 - nodes) ./ (1 + nodes);
weights = (2 * sqrt(tau) / pi) * quadratureWeights ./ (1 + nodes);
end

function y = sinc_invsqrt(A, b, halfWidth)
%SINC_INVSQRT Sinc-quadrature approximation to A^(-1/2)*b.
%   y = sinc_invsqrt(A,b,q) uses 2*q+1 solves and h=2*pi/sqrt(q),
%   with symmetric truncation of the transformed Stieltjes integral.
%   A is Hermitian positive definite and q is a positive integer.

[shifts, weights] = sinc_rule(halfWidth);
y = partial_fraction_action(A, b, shifts, weights);
end

function [shifts, weights] = sinc_rule(halfWidth)
% Set s=exp(y) in the Stieltjes integral, giving
% x^(-1/2) = (1/pi)*integral_{-Inf}^Inf exp(y/2)/(x+exp(y)) dy.
% Apply the trapezoidal rule at y_j=j*h, j=-q,...,q.
%
% Poles of the transformed integrand have imaginary part +/-pi. The
% leading discretization and tail scales are exp(-2*pi^2/h) and
% exp(-q*h/2). Balancing these exponents gives h=2*pi/sqrt(q).
% This mesh width balances the leading asymptotic error exponents.

meshWidth = 2 * pi / sqrt(halfWidth);
logNodes = (-halfWidth:halfWidth) * meshWidth;
shifts = exp(logNodes);
weights = (meshWidth / pi) * exp(logNodes / 2);
end

function y = zolotarev_invsqrt(A, b, numberOfPoles, interval)
%ZOLOTAREV_INVSQRT Zolotarev approximation to A^(-1/2)*b.
%   y = zolotarev_invsqrt(A,b,N,[a,z]) uses N shifted solves. A is
%   Hermitian positive definite with spectrum in [a,z]. Normalization
%   balances the relative scalar error on [a,z].

[shifts, weights] = zolotarev_coefficients(interval(1), interval(2), numberOfPoles);
y = partial_fraction_action(A, b, shifts, weights);
end

function [shifts, weights] = zolotarev_coefficients(a, z, numberOfPoles)
% Explicit type-(ell-1,ell) coefficients from Chiu et al.
% Reference: https://arxiv.org/abs/hep-lat/0206007
%
% Normalize by balancing the extrema of the relative scalar error.

ellipticParameter = 1 - a/z;
ellipticStep = ellipke(ellipticParameter) / (2 * numberOfPoles);
indices = 1:2*numberOfPoles-1;

[sn, cn, dn] = ellipj(indices * ellipticStep, ellipticParameter);
interlacedPoints = (sn ./ cn).^2;

% These are positive magnitudes; the actual poles and zeros are negative.
poleMagnitudes = interlacedPoints(1:2:end);
zeroMagnitudes = interlacedPoints(2:2:end);

relativeShape = @(x) sqrt(x) ...
    * prod((x + zeroMagnitudes) ./ (x + poleMagnitudes(1:end-1))) ...
    / (x + poleMagnitudes(end));

normalization = 2 / (relativeShape(1) + relativeShape(1 / dn(1)^2));
shifts = a * poleMagnitudes;
weights = zeros(size(shifts));

% Partial-fraction weights are residues at the poles. Pairing the
% interlaced factors avoids expanding high-degree numerator/denominator
% polynomials and avoids large intermediate products.
for pole = 1:numberOfPoles
    leftIndices = 1:pole-1;
    rightIndices = pole:numberOfPoles-1;

    leftFactors = (zeroMagnitudes(leftIndices) - poleMagnitudes(pole)) ...
        ./ (poleMagnitudes(leftIndices) - poleMagnitudes(pole));

    rightFactors = (zeroMagnitudes(rightIndices) - poleMagnitudes(pole)) ...
        ./ (poleMagnitudes(rightIndices + 1) - poleMagnitudes(pole));

    weights(pole) = sqrt(a) * normalization * prod(leftFactors) * prod(rightFactors);
end
end

function y = bura_invsqrt(A, b, numberOfPoles, spectralMinimum)
%BURA_INVSQRT Approximate A^(-1/2)*b by r(a*A^(-1))*b/sqrt(a).
%   r is the type-(N,N) minimax approximation to sqrt(t) on [0,1].
%   BRASIL determines its interpolation nodes by equilibrating error peaks.
%   Partial fractions then give N shifted solves and a constant multiple
%   of b; neither A^(-1) nor a dense matrix function is formed.

assert(numberOfPoles >= 1 && numberOfPoles == floor(numberOfPoles), ...
    'The BURA degree must be a positive integer.');
assert(isfinite(spectralMinimum) && spectralMinimum > 0, ...
    'Supply a positive lower spectral bound.');
squareRoots = sqrt(bura_sqrt_nodes(numberOfPoles)).';

% For interpolation nodes t_i=s_i^2, write
% r(s^2)=s*(1-B(s))/(1+B(s)), B(s)=prod_i((s-s_i)/(s+s_i)).
% The poles -u_j^2 satisfy sum_i atan(u_j/s_i)=j*pi.
poleMagnitudes = zeros(numberOfPoles, 1);
options = optimset('TolX', realmin, 'Display', 'off');
for pole = 1:numberOfPoles
    angle = pole*pi/numel(squareRoots);
    bracket = [min(squareRoots), max(squareRoots)] * tan(angle);
    radius = fzero(@(u) sum(atan(u./squareRoots)) - pole*pi, bracket, options);
    poleMagnitudes(pole) = radius^2;
end

% Substitution t=a/x gives a positive constant and positive residues.
shifts = spectralMinimum ./ poleMagnitudes;
weights = 2*sqrt(spectralMinimum) ./ (poleMagnitudes .* ...
    sum(squareRoots ./ (poleMagnitudes + squareRoots.^2), 2));
constant = 1 / (sqrt(spectralMinimum) * sum(1./squareRoots));
y = constant*b + partial_fraction_action(A, b, shifts, weights);
end

function nodes = bura_sqrt_nodes(degree)
% BRASIL specialized to sqrt(t) on [0,1]; see Hofreither, Section 3.
% Tapered exponential initial nodes resolve the endpoint singularity.

count = 2*degree + 1;
nodes = exp(-2*pi*(sqrt(count) - sqrt((1:count).' - 0.5)));
for iteration = 1:2100
    [locations, peaks] = bura_error_peaks(nodes);
    deviation = max(peaks)/min(peaks) - 1;
    if deviation < 1e-6
        break
    end

    if iteration <= 100
        % Initialize by moving a node to the largest-error region.
        [~, smallest] = min(peaks);
        [~, largest] = max(peaks);
        next = locations(largest);
        if next == 0
            next = nodes(1)/4;
        elseif next == 1
            next = (nodes(end) + 3)/4;
        end
        candidates = [max(1, smallest-1), min(count, smallest)];
        [~, farther] = max(abs(nodes(candidates) - next));
        nodes(candidates(farther)) = next;
        nodes = sort(nodes);
    else
        % Shrink intervals with large errors and enlarge those with small errors.
        average = mean(peaks);
        spread = max(abs(peaks - average));
        stepSize = min(0.05, 0.05*spread/average);
        lengths = diff([0; nodes; 1]) .* (1-stepSize).^((peaks-average)/spread);
        partition = cumsum(lengths)/sum(lengths);
        nodes = partition(1:end-1);
    end
end
assert(deviation < 1e-6, 'BURA error peaks did not reach equioscillation.');
end

function [locations, peaks] = bura_error_peaks(nodes)
% Golden-section searches locate one error peak per interior interval.
% The two outer intervals attain their maxima at the endpoints 0 and 1.

squareRoots = sqrt(nodes).';
left = nodes(1:end-1);
right = nodes(2:end);
fraction = (sqrt(5)-1)/2;
for search = 1:40
    x1 = right - fraction*(right-left);
    x2 = left + fraction*(right-left);
    value1 = abs(bura_sqrt_error(x1, squareRoots));
    value2 = abs(bura_sqrt_error(x2, squareRoots));
    moveRight = value1 < value2;
    left(moveRight) = x1(moveRight);
    right(~moveRight) = x2(~moveRight);
end
locations = [0; (left+right)/2; 1];
peaks = abs(bura_sqrt_error(locations, squareRoots));
end

function error = bura_sqrt_error(t, squareRoots)
% Evaluate sqrt(t)-r(t) without subtracting nearly equal approximations.
s = sqrt(t(:));
product = prod((s-squareRoots)./(s+squareRoots), 2);
error = 2*s.*product./(1+product);
error(s == 0) = -1/sum(1./squareRoots);
end

function y = partial_fraction_action(A, b, shifts, weights)
%PARTIAL_FRACTION_ACTION Sum weighted shifted inverses applied to b.
%   partial_fraction_action(A,b,shifts,weights) applies a rational function
%   in partial-fraction form. Its poles are -shifts. No symmetry assumption
%   is needed, but every shifted matrix must be invertible.

assert(numel(shifts) == numel(weights), 'Provide one weight per shift.');
identity = speye(size(A, 1));
y = zeros(size(b));
for term = 1:numel(shifts)
    shiftedSolution = (A + shifts(term) * identity) \ b;
    y = y + weights(term) * shiftedSolution;
end
end
