function [eigenvectors, eigenvalues] = reference_spectrum(A)
%REFERENCE_SPECTRUM Dense reference decomposition for the test problems.
%
% Compute eigenvectors and eigenvalues for reference matrix-function actions.
% The algorithms form y_ref = Q*(f(lambda).*(Q'*b)) in double precision from
% this dense eigendecomposition, also computed in double precision.
% The endpoints supply spectral bounds for approximations and error bounds.
%
% These examples assume that A is Hermitian positive definite.

symmetryError = norm(A - A', 'fro');
assert(symmetryError <= 1e-12 * norm(A, 'fro'), 'A must be Hermitian.');

% Symmetrization removes only a possible roundoff-sized asymmetry.
hermitianMatrix = full((A + A') / 2);
[eigenvectors, eigenvalues] = eig(hermitianMatrix, 'vector');

assert(all(eigenvalues > 0), 'A must be positive definite.');
end
