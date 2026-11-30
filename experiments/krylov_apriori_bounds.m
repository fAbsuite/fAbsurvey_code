function data = krylov_apriori_bounds()
%KRYLOV_APRIORI_BOUNDS Compare Krylov errors with a priori bounds.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'algorithms'));

%% Problem setup: edit this section.
% The displayed bounds are specific to these two functions.
time = 0.3;
fExp = @(x) exp(-time * x);
fInv = @(x) 1 ./ sqrt(x);
matrixSize = 1000;

% Both functions are evaluated on each (A,b) pair.
A1 = spdiags(linspace(0.1, 10, matrixSize).', 0, matrixSize, matrixSize);
b1 = ones(size(A1, 1), 1);
b1 = b1 / norm(b1);

A2 = spdiags(linspace(0.01, 100, matrixSize).', 0, matrixSize, matrixSize);
b2 = ones(size(A2, 1), 1);
b2 = b2 / norm(b2);

%% Numerical settings.
maxExponentialDimensions = [18, 43];
maxInverseSqrtDimensions = [165, 250];
matrices = {A1, A2};
startingVectors = {b1, b2};
numberOfProblems = numel(matrices);
panels = cell(2, numberOfProblems);
headings = cell(2, numberOfProblems);

for problem = 1:numberOfProblems
    A = matrices{problem};
    b = startingVectors{problem};
    % Reference actions from a dense double-precision eigendecomposition.
    [referenceVectors, referenceValues] = reference_spectrum(A);
    referenceCoefficients = referenceVectors' * b;
    interval = [min(referenceValues), max(referenceValues)];

    %% Exponential action and its a priori bound.
    % Lanczos projection, compared with the exponential bound.
    [~, history] = lanczos_action(fExp, A, b, maxExponentialDimensions(problem));
    reference = referenceVectors * (fExp(referenceValues) .* referenceCoefficients);
    dimension = (1:size(history, 2)).';
    forwardError = vecnorm(reference - history).';
    bound = lanczos_bounds('exponential', interval, dimension, norm(b), time);
    exponentialTable = table(dimension, forwardError, bound, ...
        'VariableNames', {'iter', 'error', 'bound'});

    %% Inverse-square-root action and its a priori bound.
    % Lanczos projection, compared with the geometric Stieltjes bound.
    [~, history] = lanczos_action(fInv, A, b, maxInverseSqrtDimensions(problem));
    reference = referenceVectors * (fInv(referenceValues) .* referenceCoefficients);
    dimension = (1:size(history, 2)).';
    forwardError = vecnorm(reference - history).';
    bound = lanczos_bounds('invsqrt', interval, dimension, norm(b));
    inverseSqrtTable = table(dimension, forwardError, bound, ...
        'VariableNames', {'iter', 'error', 'bound'});

    panels{1, problem} = exponentialTable;
    panels{2, problem} = inverseSqrtTable;
    data.(sprintf('exponential%d', problem)) = exponentialTable;
    data.(sprintf('invsqrt%d', problem)) = inverseSqrtTable;
    headings{1, problem} = sprintf('exp(-%gA)b, [%g, %g]', time, interval);
    headings{2, problem} = sprintf('Inverse square root, [%g, %g]', interval);
end

fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1, 1, 6.6, 5.8]);
layout = tiledlayout(fig, 2, numberOfProblems, ...
    'TileSpacing', 'compact', 'Padding', 'loose');
yLimits = {[1e-17, 100], [1e-15, 100]};
for row = 1:2
    for problem = 1:numberOfProblems
        results = panels{row, problem};
        paper_plot(layout, results.iter, results{:, 2:3}, ...
            {'Forward error', 'A priori bound'}, headings{row, problem}, ...
            'Krylov dimension m', yLimits{row});
    end
end
save_figure(fig, mfilename, data);
end