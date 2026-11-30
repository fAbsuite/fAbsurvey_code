function data = krylov_error_estimators()
%KRYLOV_ERROR_ESTIMATORS Compare Lanczos error estimators.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'algorithms'));

%% Problem setup: edit this section.
% The estimator formulas below are specific to these function families.
timeSteps = [0.1, 2];
exponentialFunctions = {
    @(x) exp(-timeSteps(1) * x)
    @(x) exp(-timeSteps(2) * x)
};
inverseSqrtFunction = @(x) 1 ./ sqrt(x);

matrixSize = 1000;
spectrum = linspace(0.01, 100, matrixSize).';
A = spdiags(spectrum, 0, matrixSize, matrixSize);
b = ones(size(A, 1), 1);
b = b / norm(b);

%% Numerical settings.
timeNames = {'t01', 't2'};
maxExponentialDimensions = [30, 100];
maxInverseSqrtDimension = 250;
differenceDelay = 2;
quadratureSteps = 5;

% Reference actions from a dense double-precision eigendecomposition.
[referenceVectors, referenceValues] = reference_spectrum(A);
referenceCoefficients = referenceVectors' * b;
interval = [min(referenceValues), max(referenceValues)];

%% Exponential: call each estimator on the same Lanczos data.
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1, 1, 6.6, 6]);
layout = tiledlayout(fig, 2, 1, 'TileSpacing', 'compact', 'Padding', 'loose');
labels = {'Forward error', 'Difference, d = 2', 'Saad', 'Jawecki', ...
    'Contour, exact system error', 'Contour, system bound', 'ODE residual bound'};

for problem = 1:numel(timeSteps)
    time = timeSteps(problem);
    f = exponentialFunctions{problem};
    requestedSteps = maxExponentialDimensions(problem);
    [~, history, V, T, beta] = lanczos_action(f, A, b, requestedSteps + differenceDelay);
    count = min(requestedSteps, size(T, 1));
    smallT = T(1:count, 1:count);
    smallBeta = beta(1:count);
    dimension = (1:count).';
    reference = referenceVectors * (f(referenceValues) .* referenceCoefficients);
    forwardError = vecnorm(reference - history(:, 1:count)).';

    fprintf('Computing exponential estimators, t=%g.\n', time);
    % Difference: norm(y_{m+d}-y_m), with d=differenceDelay.
    difference = iterate_difference(history, differenceDelay);
    % Saad: first term of the exponential error expansion.
    saad = exponential_estimators('saad', smallT, smallBeta, norm(b), time);
    % Jawecki: product/factorial bound from the Lanczos coefficients.
    jawecki = exponential_estimators('jawecki', smallBeta, norm(b), time);
    % ODE residual bound using the maximum residual norm on [0,time].
    residualBound = exponential_estimators('residual', smallT, smallBeta, ...
        norm(b), time, interval(1));
    % Contour bounds using direct shifted solves or auxiliary Radau quadrature.
    contourBounds = exponential_estimators('contour', A, V, smallT, smallBeta, ...
        norm(b), time, interval, quadratureSteps);

    results = table(dimension, forwardError, difference(1:count), saad, jawecki, ...
        contourBounds(:, 1), contourBounds(:, 2), residualBound, ...
        'VariableNames', {'iter', 'error', 'diff', 'saad', 'jawecki', ...
        'contour_ex', 'contour_gm', 'res'});
    exponentialData.(timeNames{problem}) = results;
    ax = paper_plot(layout, dimension, results{:, 2:end}, labels, ...
        sprintf('exp(-%gA)b', time), 'Krylov dimension m', [1e-17, 100]);
    if problem == 1
        legend(ax, 'off');
    else
        key = legend(ax);
        key.NumColumns = 3;
        key.Layout.Tile = 'south';
    end
end
save_figure(fig, [mfilename, '_exponential'], exponentialData);

%% Inverse square root: direct quadrature and full-cut contour bounds.
% Gauss/Radau quadrature bounds the squared error norm; contour variants
% use direct shifted solves or Radau bounds for the shifted-system errors.
[~, history, V, T, beta] = lanczos_action(inverseSqrtFunction, A, b, ...
    maxInverseSqrtDimension + differenceDelay);
count = min(maxInverseSqrtDimension, size(T, 1));
dimension = (1:count).';
reference = referenceVectors * (inverseSqrtFunction(referenceValues) .* referenceCoefficients);
forwardError = vecnorm(reference - history(:, 1:count)).';
difference = iterate_difference(history, differenceDelay);
[contourBounds, lowerBound, upperBound] = invsqrt_estimators(A, V, ...
    T(1:count, 1:count), beta(1:count), norm(b), interval, quadratureSteps);

inverseSqrtData = struct;
inverseSqrtData.invsqrt = table(dimension, forwardError, difference(1:count), ...
    contourBounds(:, 1), contourBounds(:, 2), lowerBound, upperBound, ...
    'VariableNames', {'iter', 'error', 'diff', 'contour_ex', 'contour_gm', 'gmlb', 'gmub'});
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1, 1, 6.6, 3.5]);
layout = tiledlayout(fig, 1, 1, 'Padding', 'loose');
labels = {'Forward error', 'Difference, d = 2', 'Contour, exact system error', ...
    'Contour, system bound', 'Gauss lower', 'Radau upper'};
ax = paper_plot(layout, dimension, inverseSqrtData.invsqrt{:, 2:end}, labels, ...
    'Inverse square root', 'Krylov dimension m', [1e-14, 100]);
key = legend(ax);
key.NumColumns = 3;
save_figure(fig, [mfilename, '_invsqrt'], inverseSqrtData);

data = exponentialData;
data.invsqrt = inverseSqrtData.invsqrt;
end