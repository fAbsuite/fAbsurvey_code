function estimates = exponential_estimators(method, varargin)
%EXPONENTIAL_ESTIMATORS Error estimates from computed Lanczos data.
%   exponential_estimators('saad',T,beta,norm(b),t) returns the first
%   exponential error-series term at each leading dimension.
%   exponential_estimators('jawecki',beta,norm(b),t) returns the
%   product/factorial bound.
%   exponential_estimators('residual',T,beta,norm(b),t,a) evaluates the
%   ODE residual bound with a positive lower spectral bound a.
%   exponential_estimators('contour',A,V,T,beta,norm(b),t,[a,z],k) returns
%   two columns: exact shifted-system errors and k-step Radau bounds.
%
%   Only the selected estimator is computed.
%   Numerical maximization/quadrature do not provide interval certification.
%
%   References:
%   Y. Saad, Analysis of some Krylov subspace approximations to the matrix
%      exponential operator, SIAM J. Numer. Anal., 29 (1992), pp. 209-228.
%   T. Jawecki, W. Auzinger, and O. Koch, Computable upper error bounds for
%      Krylov approximations to matrix exponentials and associated
%      phi-functions, BIT, 60 (2020), pp. 157-197.
%   M. A. Botchev, V. Grimm, and M. Hochbruck, Residual, restarting, and
%      Richardson iteration for the matrix exponential, SIAM J. Sci.
%      Comput., 35 (2013), pp. A1376-A1397.
%   T. Chen, A. Greenbaum, C. Musco, and C. Musco, Error bounds for
%      Lanczos-based matrix function approximation, SIAM J. Matrix Anal.
%      Appl., 43 (2022), pp. 787-811.
%   A. Frommer, K. Kahl, Th. Lippert, and H. Rittich, 2-norm error bounds
%      and estimates for Lanczos approximations to linear systems and
%      rational matrix functions, SIAM J. Matrix Anal. Appl., 34 (2013),
%      pp. 1046-1065.

switch method
    case 'saad'
        estimate = @saad_estimate;
    case 'jawecki'
        estimate = @jawecki_bound;
    case 'residual'
        estimate = @exponential_residual_bound;
    case 'contour'
        estimate = @exponential_contour_bounds;
    otherwise
        error('Unknown exponential estimator: %s.', method);
end
estimates = estimate(varargin{:});
end

function estimates = saad_estimate(T, beta, bNorm, time)
%SAAD_ESTIMATE First error-series term for the exponential.
%   estimates = saad_estimate(T,beta,norm(b),t) uses the Lanczos data from
%   lanczos or lanczos_action and returns one estimate per leading dimension.
%   An augmented exponential evaluates t*phi_1(-t*T_m)*e_1.

count = size(T, 1);
estimates = zeros(count, 1);
for dimension = 1:count
    smallT = T(1:dimension, 1:dimension);
    firstVector = eye(dimension, 1);
    augmentedMatrix = [-smallT, firstVector; zeros(1, dimension + 1)];
    augmentedExponential = expm(time * augmentedMatrix);
    estimates(dimension) = bNorm * beta(dimension) ...
        * abs(augmentedExponential(dimension, dimension + 1));
end
end

function bound = jawecki_bound(beta, bNorm, time)
%JAWECKI_BOUND Product/factorial error bound for the exponential.
%   bound = jawecki_bound(beta,norm(b),t) evaluates
%   norm(b)*prod(beta(1:m))*t^m/m! for each m. A is assumed Hermitian
%   positive semidefinite. Logarithms avoid large products and factorials.

dimensions = (1:numel(beta)).';
logGamma = log(bNorm) + cumsum(log(beta(:)));
bound = exp(logGamma + dimensions * log(time) - gammaln(dimensions + 1));
end

function bound = exponential_residual_bound(T, beta, bNorm, time, spectralMinimum)
%EXPONENTIAL_RESIDUAL_BOUND ODE residual bound for exp(-time*A)*b.
%   bound = exponential_residual_bound(T,beta,norm(b),t,a) returns one
%   bound per leading Lanczos dimension. A is Hermitian positive definite
%   with lambda_min(A)>=a>0. The semigroup constants are C_A=1, omega=a.
%   The scalar residual factor is maximized numerically on [0,t]; this
%   implementation does not provide an interval-certified maximum.

count = size(T, 1);
bound = zeros(count, 1);
semigroupIntegral = -expm1(-time * spectralMinimum) / spectralMinimum;
for dimension = 1:count
    maximumFactor = residual_maximum(T(1:dimension, 1:dimension), time);
    bound(dimension) = bNorm * beta(dimension) * maximumFactor * semigroupIntegral;
end
end

function maximumValue = residual_maximum(T, time)
% Numerically maximize |e_m'*exp(-s*T)*e_1| for 0 <= s <= time.
% A grid brackets candidate peaks, then fminbnd refines each bracket.
% This is a numerical maximization, not an interval-certified result.

[eigenvectors, eigenvalues] = eig(T, 'vector');
coefficients = eigenvectors(end, :) .* conj(eigenvectors(1, :));
residualComponent = @(s) abs(coefficients * exp(-eigenvalues * s));

timeGrid = linspace(0, time, 200);
sampledValues = residualComponent(timeGrid);
maximumValue = max(sampledValues);

localMaximum = sampledValues(2:end - 1) >= sampledValues(1:end - 2) ...
    & sampledValues(2:end - 1) >= sampledValues(3:end);
peakIndices = find(localMaximum) + 1;

for peak = peakIndices
    leftEndpoint = timeGrid(peak - 1);
    rightEndpoint = timeGrid(peak + 1);

    [~, negativePeakValue] = fminbnd( ...
        @(s) -residualComponent(s), leftEndpoint, rightEndpoint);

    maximumValue = max(maximumValue, -negativePeakValue);
end
end

function bounds = exponential_contour_bounds(A, V, T, beta, bNorm, time, interval, quadratureSteps)
%EXPONENTIAL_CONTOUR_BOUNDS Stadium-contour bounds from shifted-system errors.
%   bounds = exponential_contour_bounds(A,V,T,beta,norm(b),t,[a,z],k)
%   uses Lanczos data for a Hermitian positive definite A. V must include
%   the next vector when beta(m)>0. Each row corresponds to a leading
%   dimension. Column 1 uses exact shifted-system errors; column 2 uses
%   a Radau upper bound from k auxiliary Lanczos steps. No reference action
%   is needed. Contour quadrature is numerical, not interval certified.

count = size(T, 1);
bounds = zeros(count, 2);
logGamma = log(bNorm) + cumsum(log(beta));
for dimension = 1:count
    if beta(dimension) == 0
        continue
    end
    nextVector = V(:, dimension + 1);
    [~, J, auxiliaryBeta] = lanczos(A, nextVector, quadratureSteps);
    R = radau_matrix(J, auxiliaryBeta(end), interval(1));
    bounds(dimension, :) = exponential_contour_integral(A, nextVector, ...
        T(1:dimension, 1:dimension), logGamma(dimension), R, ...
        time, interval(1), interval(2));
end
end

function bounds = exponential_contour_integral(A, nextVector, T, logGamma, radauMatrix, ...
    time, spectralMinimum, spectralMaximum)
%EXPONENTIAL_CONTOUR_INTEGRAL Evaluate the exponential contour error bounds.
%
% bounds(1) uses exact shifted-system errors; bounds(2) uses Gauss-Radau
% upper bounds. Each integrates a norm bound on a stadium enclosing the
% spectral interval, then selects the best height from a fixed grid.
%
% For the next Lanczos vector v and Gamma=norm(b)*prod(beta(1:m)),
%
%   |det(T-w*I)| * norm(err_m(w)) = Gamma * norm((A-w*I)^(-1)*v).
%
% We use logGamma to avoid forming large products or tiny determinants.
% Rows below correspond to contour nodes; columns to reference shifts w.

%% Choose reference shifts and compute the two inverse norms.
numberOfShifts = 31;
numberOfHeights = 25;
quadratureNodeCounts = [1024, 2048];

smallestShift = min(spectralMinimum, 1/time) / 100;
largestShift = 100 * max([spectralMaximum, ...
    spectralMaximum - spectralMinimum, 1/time, 1]);

shiftMagnitudes = logspace(log10(smallestShift), ...
    log10(largestShift), numberOfShifts - 1);
referenceShifts = [0, -shiftMagnitudes];

identity = speye(size(A, 1));
radauIdentity = eye(size(radauMatrix));
radauFirstVector = eye(size(radauMatrix, 1), 1);
inverseNorms = zeros(numberOfShifts, 2);

for shiftIndex = 1:numberOfShifts
    shift = referenceShifts(shiftIndex);

    % Evaluate the inverse norm by a direct shifted solve.
    inverseNorms(shiftIndex, 1) = norm((A - shift * identity) \ nextVector);

    % Bound the inverse norm with Gauss-Radau quadrature.
    inverseNorms(shiftIndex, 2) = norm( ...
        (radauMatrix - shift * radauIdentity) \ radauFirstVector);
end

ritzValues = eig(T);
heightGrid = (spectralMaximum - spectralMinimum) ...
    * logspace(-3, 1.3, numberOfHeights);
bounds = [Inf, Inf];

%% Integrate on each candidate contour.
for height = heightGrid
    values = zeros(2, 2);

    for level = 1:2
        [contourPoints, arcLengthWeights] = stadium_nodes( ...
            height, quadratureNodeCounts(level), ...
            spectralMinimum, spectralMaximum);

        logDenominator = sum(log(abs(contourPoints - ritzValues.')), 2);
        logBase = -time * real(contourPoints) ...
            + log(arcLengthWeights / (2*pi)) - logDenominator;

        % Maximize |(x-w)/(x-z)| over the spectral interval. Its maximum
        % occurs at an endpoint or at the stationary point given below.
        endpointAtMinimum = abs( ...
            (spectralMinimum - referenceShifts) ./ (spectralMinimum - contourPoints));
        endpointAtMaximum = abs( ...
            (spectralMaximum - referenceShifts) ./ (spectralMaximum - contourPoints));
        ratioBound = max(endpointAtMinimum, endpointAtMaximum);

        stationaryPoint = (abs(contourPoints).^2 ...
            - real(contourPoints) .* referenceShifts) ...
            ./ (real(contourPoints) - referenceShifts);

        useStationaryPoint = spectralMinimum < stationaryPoint ...
            & stationaryPoint <= spectralMaximum;
        interiorValues = abs(contourPoints - referenceShifts) ...
            ./ abs(imag(contourPoints));
        ratioBound(useStationaryPoint) = interiorValues(useStationaryPoint);

        for boundType = 1:2
            % Every reference shift gives a bound at each contour point.
            % Take the smallest of them before integrating.
            shiftTerms = log(inverseNorms(:, boundType).') + log(ratioBound);
            logIntegrand = logBase + logGamma + min(shiftTerms, [], 2);

            % Logarithmic summation avoids overflow on distant contours.
            largestLogValue = max(logIntegrand);
            values(level, boundType) = exp(largestLogValue ...
                + log(sum(exp(logIntegrand - largestLogValue))));
        end
    end

    % Comparing two resolutions is a numerical accuracy check, not an
    % interval-certified enclosure. Retain the larger quadrature value.
    contourBounds = max(values, [], 1) * (1 + 1e-8);
    bounds = min(bounds, contourBounds);
end
end

function [points, weights] = stadium_nodes(height, numberOfNodes, a, z)
% Two horizontal segments and two semicircles surround [a,z].
% Only arc length enters the bound, so traversal direction is immaterial.

leftCenter = 0.1 * a;
rightCenter = z + 0.01 * (z - a);
nodesPerSegment = numberOfNodes / 4;

midpoints = ((1:nodesPerSegment).' - 0.5) / nodesPerSegment;
horizontalNodes = leftCenter + (rightCenter - leftCenter) * midpoints;
angles = -pi/2 + pi * midpoints;

points = [
    horizontalNodes + 1i * height
    rightCenter + height * exp(1i * angles)
    flipud(horizontalNodes) - 1i * height
    leftCenter - height * exp(1i * angles)
];

horizontalWeight = (rightCenter - leftCenter) / nodesPerSegment;
circularWeight = height * pi / nodesPerSegment;
weights = repmat([
    horizontalWeight * ones(nodesPerSegment, 1)
    circularWeight * ones(nodesPerSegment, 1)
], 2, 1);
end
