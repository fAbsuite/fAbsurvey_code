%RUN_EXPERIMENTS Run all numerical examples accompanying the survey.
%
% Run this command from the experiments directory. Each experiment can also
% be run on its own. Edit its problem setup to change f, A, or b.

% Section 4: prescribed polynomial and rational approximations.
comparisonPrescribedPolynomialData = comparison_prescribed_polynomial_methods();
comparisonPrescribedRationalData = comparison_prescribed_rational_methods();

% Section 5: Lanczos convergence bounds and error estimators.
krylovAprioriBoundsData = krylov_apriori_bounds();
krylovErrorEstimatorsData = krylov_error_estimators();

% Section 6: compare polynomial and rational Krylov spaces.
comparisonRationalKrylovData = comparison_rational_krylov_methods();

outputDirectory = fullfile(fileparts(mfilename('fullpath')), 'output');
fprintf('Figures and numerical tables are in %s\n', outputDirectory);