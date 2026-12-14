function data = comparison_prescribed_rational_methods(f, matrices, startingVectors)
%COMPARISON_PRESCRIBED_RATIONAL_METHODS Compare prescribed rational methods.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'algorithms'));

%% Numerical settings.
maxSolves = [61, 121];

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

    % Gauss-Jacobi substitution scale balancing the spectral endpoints.
    tau = sqrt(prod(interval));
    solveCounts = (1:maxSolves(problem)).';
    gaussJacobiErrors = zeros(size(solveCounts));
    sincErrors = nan(size(solveCounts));
    zolotarevErrors = zeros(size(solveCounts));
    buraErrors = zeros(size(solveCounts));

    for numberOfSolves = solveCounts.'
        % Gauss-Jacobi quadrature of the transformed Stieltjes integral.
        y = rational_action('gauss-jacobi', A, b, numberOfSolves, tau);
        gaussJacobiErrors(numberOfSolves) = norm(reference - y);
        
        % Zolotarev approximation with balanced relative scalar error.
        y = rational_action('zolotarev', A, b, numberOfSolves, interval);
        zolotarevErrors(numberOfSolves) = norm(reference - y);

        % BURA of sqrt(t) on [0,1], scaled by the lower spectral bound.
        y = rational_action('bura', A, b, numberOfSolves, interval(1));
        buraErrors(numberOfSolves) = norm(reference - y);

        % Sinc quadrature of the logarithmically transformed Stieltjes integral.
        % Symmetric sinc truncation has 2*q+1 nodes, q>=1.
        if numberOfSolves >= 3 && mod(numberOfSolves, 2) == 1
            q = (numberOfSolves - 1) / 2;
            y = rational_action('sinc', A, b, q);
            sincErrors(numberOfSolves) = norm(reference - y);
        end
    end

    results = table(solveCounts, gaussJacobiErrors, sincErrors, zolotarevErrors, ...
        buraErrors, 'VariableNames', {'solves', 'gauss_jacobi', 'sinc', ...
        'zolotarev', 'bura'});
    data.(sprintf('problem%d', problem)) = results;
    heading = sprintf('Spectrum in [%g, %g]', interval(1), interval(2));
    paper_plot(layout, solveCounts, results{:, 2:end}, ...
        {'Gauss-Jacobi', 'Sinc', 'Zolotarev', 'BURA'}, ...
        heading, 'Shifted solves', [1e-17, 3]);
end
save_figure(fig, mfilename, data);
end
