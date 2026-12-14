%RUN_EXPERIMENTS Run all numerical examples accompanying the survey.
%
% Run this command from the experiments directory. Each experiment can also
% be run on its own. Edit the problem setup here to change f, A, or b.

n = 1000;
unitOnes = @(A) ones(size(A, 1), 1) / sqrt(size(A, 1));
fInv = @(x) 1 ./ sqrt(x);
t = 0.3;
fExp = @(x) exp(-t * x);

%% Section 4: prescribed polynomial methods.
% comparison_prescribed_polynomial_methods.pdf.
A1 = spdiags(linspace(0.01, 100, n).', 0, n, n);
clustered = [linspace(0.01, 0.1, n/2), linspace(90, 100, n/2)].';
A2 = spdiags(clustered, 0, n, n);
matrices = {A1, A2};
vectors = {unitOnes(A1), unitOnes(A2)};
clusters = {[], [0.01, 0.1; 90, 100]};
headings = {'Equispaced spectrum', 'Two spectral clusters'};

dataPolynomial = comparison_prescribed_polynomial_methods( ...
    t, fExp, matrices, vectors, clusters, headings);

%% Section 4: prescribed rational methods.
% comparison_prescribed_rational_methods.pdf.
A1 = spdiags(linspace(0.1, 10, n).', 0, n, n);
A2 = matrices{1};
matrices = {A1, A2};
vectors = {unitOnes(A1), unitOnes(A2)};

dataRational = comparison_prescribed_rational_methods(fInv, matrices, vectors);

%% Section 5: a priori bounds: krylov_apriori_bounds.
l1 = 0.1; ln = 10;
A1 = spdiags(linspace(l1, ln, n).', 0, n, n);
% Strakos matrix
rho = 0.65;
l(1) = l1;
for j=2:n-1
   l(j) = l1 + (j-1)/(n-1)*(ln-l1)*rho^(n-j);
end
l(n) = ln;
SM = spdiags(l.',0,n,n);

dataBounds = krylov_apriori_bounds(t, fExp, fInv, {A1, SM}, vectors);

%% Section 5: error estimators.
% krylov_error_estimators_exponential.pdf and krylov_error_estimators_invsqrt.pdf.
times = [0.1, 2];
functions = {
    @(x) exp(-times(1) * x)
    @(x) exp(-times(2) * x)
};
names = {'t01', 't2'};
A = matrices{2};
b = vectors{1};

dataEstimators = krylov_error_estimators(times, functions, fInv, names, A, b);
%% Section 6: rational Krylov comparison.
% comparison_rational_krylov_methods.pdf.
t = 2;
functions = {
    @(x) exp(-t * x)
    fInv
};
names = {'exponential', 'invsqrt'};
headings = {sprintf('exp(-%gA)b', t), 'Inverse square root'};
A = matrices{2};
b = unitOnes(A);

dataKrylov = comparison_rational_krylov_methods(t, functions, names, headings, A, b);

outputDir = fullfile(fileparts(mfilename('fullpath')), 'output');
fprintf('Figures and numerical tables are in %s\n', outputDir);
