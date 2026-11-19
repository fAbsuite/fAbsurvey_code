function [y, history, selectedPoles] = rational_krylov_action(f, A, b, poles, maxDimension)
%RATIONAL_KRYLOV_ACTION Approximate f(A)*b for Hermitian A.
%   y = rational_krylov_action(f,A,b,poles) builds a rational Arnoldi basis
%   V, then returns V*f(V'*A*V)*V'*b. f accepts a vector of eigenvalues.
%   There is one pole per basis extension; m-1 poles give dimension m.
%
%   [y,history] also returns approximations at dimensions 1,2,... .
%   Infinite poles give polynomial Krylov; alternating 0 and Inf gives
%   extended Krylov. All finite poles must avoid spectrum(A).
%   The projected operator is A, even when the basis uses inverse solves.
%
%   rational_krylov_action(f,A,b,choosePole,m) instead uses online selection
%   through choosePole(ritzValues,usedPoles); see rational_arnoldi.
%   The optional third output records the poles actually attempted.

if nargin < 5
    [V, ~, ~, selectedPoles] = rational_arnoldi(A, b, poles);
else
    [V, ~, ~, selectedPoles] = rational_arnoldi(A, b, poles, maxDimension);
end
count = size(V, 2);
if nargout > 1
    history = zeros(length(b), count);
    dimensions = 1:count;
else
    dimensions = count;
end

for dimension = dimensions
    currentBasis = V(:, 1:dimension);
    projectedMatrix = currentBasis' * (A * currentBasis);
    projectedMatrix = (projectedMatrix + projectedMatrix') / 2;
    [eigenvectors, eigenvalues] = eig(projectedMatrix, 'vector');
    coefficients = eigenvectors' * (currentBasis' * b);
    projectedAction = eigenvectors * (f(eigenvalues) .* coefficients);
    y = currentBasis * projectedAction;
    if nargout > 1
        history(:, dimension) = y;
    end
end
end
