function bound = lanczos_bounds(method, interval, dimensions, bNorm, time)
%LANCZOS_BOUNDS A priori bounds for Hermitian positive definite problems.
%   bound = lanczos_bounds('exponential',[a,z],m,norm(b),t) evaluates the
%   two exponential regimes. NaN marks dimensions outside the theorem.
%   bound = lanczos_bounds('invsqrt',[a,z],m,norm(b)) evaluates the
%   Stieltjes bound for A^(-1/2)*b. m may be a scalar or vector.
%
%   References:
%   M. Hochbruck and C. Lubich, On Krylov subspace approximations to the
%      matrix exponential operator, SIAM J. Numer. Anal., 34 (1997),
%      pp. 1911-1925.
%   K. Bergermann, M. Fasi, S. Gaudreault, X. Liu, K. Lund, S. Pozza, and
%      M. Schweitzer, Computing the action of matrix functions, preprint,
%      Section 5.1.1.

switch method
    case 'exponential'
        bound = exponential_lanczos_bound(time, interval, dimensions, bNorm);
    case 'invsqrt'
        bound = invsqrt_lanczos_bound(interval, dimensions, bNorm);
    otherwise
        error('Unknown a priori bound: %s.', method);
end
end

function bound = exponential_lanczos_bound(time, interval, dimensions, bNorm)
%EXPONENTIAL_LANCZOS_BOUND A priori bound for exp(-time*A)*b.
%   bound = exponential_lanczos_bound(t,[a,z],m,norm(b)) evaluates the two
%   regimes with rho=z/4, assuming Hermitian positive semidefinite A.
%   m may be a scalar or vector. NaN marks dimensions outside the theorem.

rhoTimesTime = interval(2) * time / 4;
bound = nan(size(dimensions));
gaussian = dimensions >= sqrt(4 * rhoTimesTime) & dimensions < 2 * rhoTimesTime;
factorial = dimensions >= 2 * rhoTimesTime;
bound(gaussian) = 10 * bNorm * exp(-dimensions(gaussian).^2 / (5 * rhoTimesTime));
bound(factorial) = 10 * bNorm * exp(-rhoTimesTime) / rhoTimesTime ...
    .* (exp(1) * rhoTimesTime ./ dimensions(factorial)).^dimensions(factorial);
end

function bound = invsqrt_lanczos_bound(interval, dimensions, bNorm)
%INVSQRT_LANCZOS_BOUND Stieltjes a priori bound for A^(-1/2)*b.
%   bound = invsqrt_lanczos_bound([a,z],m,norm(b)) assumes Hermitian
%   positive definite A with spectrum in [a,z]. m may be a scalar or vector.

a = interval(1);
z = interval(2);
conditionNumber = z / a;
factor = (sqrt(conditionNumber) - 1) / (sqrt(conditionNumber) + 1);
constant = bNorm * sqrt(z) / (a * z)^(1/4);
bound = constant * factor.^dimensions;
end
