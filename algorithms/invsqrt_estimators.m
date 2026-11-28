function [contourBounds, lowerBound, upperBound] = invsqrt_estimators( ...
    A, V, T, beta, bNorm, interval, quadratureSteps)
%INVSQRT_ESTIMATORS Contour and quadrature bounds for a Lanczos action.
%   [C,lower,upper] = invsqrt_estimators(A,V,T,beta,norm(b),[a,z],k)
%   estimates the error in the Lanczos approximation to A^(-1/2)*b, for
%   Hermitian positive definite A. Inputs V,T,beta come from lanczos or
%   lanczos_action; V includes the next vector when beta(m)>0.
%
%   Each row refers to one leading dimension. C has two columns: the full
%   negative-axis-cut bound with exact shifted-system errors, and its Radau
%   variant. lower and upper are the direct Gauss/Radau error-function bounds.
%   k extra Lanczos steps give k Gauss nodes and a k+1 node Radau extension.
%   These are floating-point evaluations of bounds, not certified enclosures.
%
%   References:
%   T. Chen, A. Greenbaum, C. Musco, and C. Musco, Error bounds for
%      Lanczos-based matrix function approximation, SIAM J. Matrix Anal.
%      Appl., 43 (2022), pp. 787-811.
%   A. Frommer, K. Kahl, Th. Lippert, and H. Rittich, 2-norm error bounds
%      and estimates for Lanczos approximations to linear systems and
%      rational matrix functions, SIAM J. Matrix Anal. Appl., 34 (2013),
%      pp. 1046-1065.
%   A. Frommer and M. Schweitzer, Error bounds and estimates for Krylov
%      subspace approximations of Stieltjes matrix functions, BIT,
%      56 (2016), pp. 865-892.

count = size(T, 1);
contourBounds = zeros(count, 2);
lowerBound = zeros(count, 1);
upperBound = zeros(count, 1);
logGamma = log(bNorm) + cumsum(log(beta));
for dimension = 1:count
    if beta(dimension) == 0
        continue
    end
    nextVector = V(:, dimension + 1);
    [~, J, auxiliaryBeta] = lanczos(A, nextVector, quadratureSteps);
    R = radau_matrix(J, auxiliaryBeta(end), interval(1));
    [gaussVectors, gaussNodes] = eig(J, 'vector');
    [radauVectors, radauNodes] = eig(R, 'vector');
    ritzValues = eig(T(1:dimension, 1:dimension));
    numberOfGaussNodes = length(gaussNodes);

    % Up to a sign, the error is g_m(A)*v_{m+1}, where
    % g_m(x)=Gamma_m/pi * integral s^(-1/2)/((x+s)*prod(theta_j+s)) ds.
    % s=a*tan(phi)^2 maps [0,pi/2) onto the positive half-line.
    evaluationPoints = [gaussNodes; radauNodes; interval(2)];
    values = integral(@(phi) error_integrand(phi, evaluationPoints, ...
        ritzValues, logGamma(dimension), interval(1)), ...
        0, pi/2, 'ArrayValued', true, 'RelTol', 2e-11, 'AbsTol', 1e-300);
    gaussValues = values(1:numberOfGaussNodes);
    radauValues = values(numberOfGaussNodes + 1:end - 1);

    % Quadrature weights are squares of the first eigenvector components.
    gaussWeights = abs(gaussVectors(1, :)).^2;
    radauWeights = abs(radauVectors(1, :)).^2;
    lowerBound(dimension) = sqrt(sum(gaussWeights(:) .* gaussValues.^2));
    upperBound(dimension) = sqrt(sum(radauWeights(:) .* radauValues.^2));

    % At reference shift zero, the full-cut bound reduces to
    % z*g_m(z)*norm(A^(-1)*v_{m+1}), with a Radau alternative for this norm.
    commonFactor = interval(2) * values(end);
    contourBounds(dimension, 1) = commonFactor * norm(A \ nextVector);
    contourBounds(dimension, 2) = commonFactor * norm(R \ eye(size(R, 1), 1));
end
end

function values = error_integrand(phi, x, ritzValues, logGamma, a)
% Substitution ds/sqrt(s)=2*sqrt(a)*(1+tan(phi)^2)*dphi.
s = a * tan(phi)^2;
logDenominator = sum(log(ritzValues + s));
residualFactor = exp(logGamma - logDenominator);
values = (2/pi) * residualFactor * sqrt(a) * (1 + tan(phi)^2) ./ (x + s);
end
