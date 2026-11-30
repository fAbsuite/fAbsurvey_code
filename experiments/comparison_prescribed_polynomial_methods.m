function data = comparison_prescribed_polynomial_methods()
%COMPARISON_PRESCRIBED_POLYNOMIAL_METHODS Compare prescribed polynomial methods.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'algorithms'));

%% Problem setup: edit this section.
% The three action routines implement exp(-time*x).
time = 0.3;
f = @(x) exp(-time * x);
matrixSize = 1000;

% First problem: equispaced eigenvalues.
equispaced = linspace(0.01, 100, matrixSize).';
A1 = spdiags(equispaced, 0, matrixSize, matrixSize);
b1 = ones(size(A1, 1), 1);
b1 = b1 / norm(b1);

% Second problem: two spectral clusters, with the same endpoints.
clustered = [linspace(0.01, 0.1, matrixSize/2), ...
             linspace(90, 100, matrixSize/2)].';
A2 = spdiags(clustered, 0, matrixSize, matrixSize);
b2 = ones(size(A2, 1), 1);
b2 = b2 / norm(b2);

% Optional cluster information for an additional Leja curve in each panel.
% Use [] when no two-interval interpolation grid is wanted.
clusterIntervals = {[], [0.01, 0.1; 90, 100]};
headings = {'Equispaced spectrum', 'Two spectral clusters'};

%% Numerical settings.
maxProducts = 84;
matrices = {A1, A2};
startingVectors = {b1, b2};

fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1, 1, 6.6, 3.2]);
layout = tiledlayout(fig, 1, numel(matrices), ...
    'TileSpacing', 'compact', 'Padding', 'loose');

for problem = 1:numel(matrices)
    A = matrices{problem};
    b = startingVectors{problem};
    % Reference action from a dense double-precision eigendecomposition.
    [referenceVectors, referenceValues] = reference_spectrum(A);
    reference = referenceVectors * (f(referenceValues) .* (referenceVectors' * b));
    interval = [min(referenceValues), max(referenceValues)];
    productCounts = (0:maxProducts).';

    %% Call the methods, then compare their approximation histories.
    % Taylor: two shifted, scaled stages, centered at the interval midpoint.
    [~, taylorHistory] = exponential_action('taylor', A, b, time, ...
        floor(maxProducts/2), 2, mean(interval));
    % Chebyshev: truncate the expansion on the full spectral interval.
    [~, chebyshevHistory] = exponential_action('chebyshev', A, b, time, maxProducts, interval);
    % Leja: evaluate the Newton interpolant using Leja points on the interval.
    [~, lejaHistory] = exponential_action('leja', A, b, time, maxProducts, interval);

    % Two degree-j Taylor stages use 2*j products; odd counts have no sample.
    taylorErrors = nan(size(productCounts));
    taylorErrors(1:2:end) = vecnorm(reference - taylorHistory).';
    chebyshevErrors = vecnorm(reference - chebyshevHistory).';
    lejaErrors = vecnorm(reference - lejaHistory).';
    results = table(productCounts, taylorErrors, chebyshevErrors, lejaErrors, ...
        'VariableNames', {'matvecs', 'taylor', 'chebyshev', 'leja'});
    labels = {'Taylor, two stages', 'Chebyshev', 'Leja, full interval'};

    if ~isempty(clusterIntervals{problem})
        % Restrict the Leja grid to the two spectral clusters.
        [~, clusterHistory] = exponential_action('leja', A, b, time, maxProducts, ...
            interval, clusterIntervals{problem});
        results.leja_two_intervals = vecnorm(reference - clusterHistory).';
        labels = [labels, {'Leja, two intervals'}]; %#ok<AGROW>
    end

    data.(sprintf('problem%d', problem)) = results;
    paper_plot(layout, productCounts, results{:, 2:end}, labels, ...
        headings{problem}, 'Matrix-vector products', [1e-17, 2]);
end
save_figure(fig, mfilename, data);
end