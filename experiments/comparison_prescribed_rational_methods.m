function data = comparison_prescribed_rational_methods()
%COMPARISON_PRESCRIBED_RATIONAL_METHODS Compare prescribed rational methods.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'algorithms'));

%% Problem setup: edit this section.
% The quadrature and Zolotarev methods implement x^(-1/2).
f = @(x) 1 ./ sqrt(x);
matrixSize = 1000;

% First problem: spectrum in [0.1,10].
firstSpectrum = linspace(0.1, 10, matrixSize).';
A1 = spdiags(firstSpectrum, 0, matrixSize, matrixSize);
b1 = ones(size(A1, 1), 1);
b1 = b1 / norm(b1);

% Second problem: a wider spectral interval.
secondSpectrum = linspace(0.01, 100, matrixSize).';
A2 = spdiags(secondSpectrum, 0, matrixSize, matrixSize);
b2 = ones(size(A2, 1), 1);
b2 = b2 / norm(b2);

%% Numerical settings.
maxSolves = [61, 121];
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

    % Gauss-Jacobi substitution scale balancing the spectral endpoints.
    tau = sqrt(prod(interval));
    solveCounts = (1:maxSolves(problem)).';
    gaussJacobiErrors = zeros(size(solveCounts));
    sincErrors = nan(size(solveCounts));
    zolotarevErrors = zeros(size(solveCounts));

    for numberOfSolves = solveCounts.'
        % Gauss-Jacobi quadrature of the transformed Stieltjes integral.
        y = rational_action('gauss-jacobi', A, b, numberOfSolves, tau);
        gaussJacobiErrors(numberOfSolves) = norm(reference - y);
        
        % Zolotarev approximation with balanced relative scalar error.
        y = rational_action('zolotarev', A, b, numberOfSolves, interval);
        zolotarevErrors(numberOfSolves) = norm(reference - y);

        % Sinc quadrature of the logarithmically transformed Stieltjes integral.
        % Symmetric sinc truncation has 2*q+1 nodes, q>=1.
        if numberOfSolves >= 3 && mod(numberOfSolves, 2) == 1
            q = (numberOfSolves - 1) / 2;
            y = rational_action('sinc', A, b, q);
            sincErrors(numberOfSolves) = norm(reference - y);
        end
    end

    results = table(solveCounts, gaussJacobiErrors, sincErrors, zolotarevErrors, ...
        'VariableNames', {'solves', 'gauss_jacobi', 'sinc', 'zolotarev'});
    data.(sprintf('problem%d', problem)) = results;
    heading = sprintf('Spectrum in [%g, %g]', interval(1), interval(2));
    paper_plot(layout, solveCounts, results{:, 2:end}, ...
        {'Gauss-Jacobi', 'Sinc', 'Zolotarev'}, heading, 'Shifted solves', [1e-17, 3]);
end
save_figure(fig, mfilename, data);
end