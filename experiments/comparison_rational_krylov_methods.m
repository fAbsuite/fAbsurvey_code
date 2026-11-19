addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'algorithms'));

%% Problem setup: edit this section.
time = 2;
f1 = @(x) exp(-time * x);
f2 = @(x) 1 ./ sqrt(x);
headings = {sprintf('exp(-%gA)b', time), 'Inverse square root'};
functionNames = {'exponential', 'invsqrt'};

matrixSize = 1000;
spectrum = linspace(0.01, 100, matrixSize).';
A = spdiags(spectrum, 0, matrixSize, matrixSize);
b = ones(size(A, 1), 1);
b = b / norm(b);

%% Numerical settings.
maxDimension = 60;
scalarFunctions = {f1, f2};

%% Reference actions and spectral endpoints.
[referenceVectors, referenceValues] = reference_spectrum(A);
referenceCoefficients = referenceVectors' * b;
spectralMinimum = min(referenceValues);
spectralMaximum = max(referenceValues);

exponentialReference = referenceVectors * ...
    (scalarFunctions{1}(referenceValues) .* referenceCoefficients);
inverseSqrtReference = referenceVectors * ...
    (scalarFunctions{2}(referenceValues) .* referenceCoefficients);
referenceActions = [exponentialReference, inverseSqrtReference];

%% Choose one pole for each basis extension.
% The starting vector already gives dimension one. Reaching dimension m
% therefore needs m-1 extensions. Infinite poles mean multiplication by A.
numberOfDimensions = min(maxDimension, size(A, 1));
numberOfExtensions = numberOfDimensions - 1;
dimension = (1:numberOfDimensions).';

polynomialPoles = Inf(1, numberOfExtensions);

% Exponential: use the asymptotic restricted-denominator rule gamma=sqrt(2)/j
% for exp(-x) on [0,Inf), with j=m_max-1. Scaling x=time*lambda gives
% xi=-j/(sqrt(2)*time), fixed by the maximum subspace dimension.
% Source: van den Eshof--Hochbruck (2006).
exponentialPole = -numberOfExtensions / (sqrt(2) * time);

% Inverse square root: the Cayley map (x-sigma)/(x+sigma) has equally
% large endpoint moduli when sigma=sqrt(a*z), giving the one-pole
% Zolotarev choice xi=-sqrt(a*z).
inverseSqrtPole = -sqrt(spectralMinimum * spectralMaximum);
repeatedPoles = [exponentialPole, inverseSqrtPole];

% Alternating zero and infinity generates the extended space, containing
% b, A^(-1)b, A*b, A^(-2)b, A^2*b, ... .
extendedPoles = repmat([0, Inf], 1, ceil(numberOfExtensions / 2));

% General rational Krylov: a nested equidistributed Zolotarev sequence.
% The two function classes use different maps of the same equidistributed
% parameters; see pole_selection.
interval = [spectralMinimum, spectralMaximum];
laplacePoles = pole_selection('eds-laplace', interval, numberOfExtensions);
cauchyPoles = pole_selection('eds-cauchy', interval, numberOfExtensions);
rationalPoles = {laplacePoles, cauchyPoles};

% Adaptive selection uses current Ritz values. The first two poles are
% -a and -z; later poles maximize the reciprocal residual factor on [-z,-a].
chooseAdaptivePole = @(ritz, used) pole_selection('adaptive', interval, ritz, used);

%% Build each approximation and plot its error against subspace dimension.
fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1, 1, 6.6, 3.5]);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'loose');

labels = {'Polynomial', 'Shift-and-invert', 'Extended', 'Rational, EDS poles', ...
    'Adaptive residual poles'};

for functionIndex = 1:length(scalarFunctions)
    poleSequences = {
        polynomialPoles
        repeatedPoles(functionIndex) * ones(1, numberOfExtensions)
        extendedPoles(1:numberOfExtensions)
        rationalPoles{functionIndex}
    };
    errors = nan(numberOfDimensions, numel(poleSequences) + 1);

    for method = 1:numel(poleSequences)
        [~, history] = rational_krylov_action(scalarFunctions{functionIndex}, ...
            A, b, poleSequences{method});
        errors(1:size(history, 2), method) = ...
            vecnorm(referenceActions(:, functionIndex) - history).';
    end

    [~, history] = rational_krylov_action(scalarFunctions{functionIndex}, ...
        A, b, chooseAdaptivePole, numberOfDimensions);
    errors(1:size(history, 2), 5) = ...
        vecnorm(referenceActions(:, functionIndex) - history).';

    data.(functionNames{functionIndex}) = array2table([dimension, errors], ...
        'VariableNames', {'iter', 'polynomial', ...
        'shift_invert', 'extended', 'rational_eds', 'adaptive'});

    paper_plot(layout, dimension, errors, labels, headings{functionIndex}, ...
        'Subspace dimension m', [1e-15, 1]);
end

save_figure(fig, mfilename, data);