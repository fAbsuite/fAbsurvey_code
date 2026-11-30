function data = comparison_prescribed_polynomial_methods(time, f, matrices, ...
    startingVectors, clusterIntervals, headings)
%COMPARISON_PRESCRIBED_POLYNOMIAL_METHODS Compare prescribed polynomial methods.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'algorithms'));

%% Numerical settings.
maxProducts = 84;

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