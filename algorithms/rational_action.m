function y = rational_action(method, A, b, varargin)
%RATIONAL_ACTION Prescribed rational matrix-function approximations.
%   y = rational_action('gauss-jacobi',A,b,N,tau) approximates A^(-1/2)*b
%   with N nodes and substitution scale tau.
%   y = rational_action('sinc',A,b,q) uses 2*q+1 nodes, q>=1.
%   y = rational_action('zolotarev',A,b,N,[a,z]) uses N poles and positive
%   spectral endpoints. These three methods assume positive definite A.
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
