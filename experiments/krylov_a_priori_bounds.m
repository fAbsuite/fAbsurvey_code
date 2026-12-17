function data = krylov_a_priori_bounds(time, fExp, fInv, matrices, startingVectors)
%KRYLOV_APRIORI_BOUNDS Compare Krylov errors with a priori bounds.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'algorithms'));

%% Numerical settings.
maxExponentialDimensions = [18, 20];
maxInverseSqrtDimensions = [165, 30];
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
xLimits = {[0, 20], [0, 20]; [0, 170], [0, 30]};
yLimits = {[1e-17, 100], [1e-15, 100]};
for row = 1:2
    for problem = 1:numberOfProblems
        results = panels{row, problem};
        ax = paper_plot(layout, results.iter, results{:, 2:3}, ...
            {'Forward error', 'A priori bound'}, headings{row, problem}, ...
            'Krylov dimension m', yLimits{row});
        xlim(ax, xLimits{row, problem});
    end
end
save_figure(fig, mfilename, data);
end