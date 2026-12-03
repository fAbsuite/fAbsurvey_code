function [y, history, V, T, beta] = lanczos_action(f, A, b, numberOfSteps)
%LANCZOS_ACTION Approximate f(A)*b for Hermitian A.
%   y = lanczos_action(f,A,b,m) builds a Lanczos basis and evaluates the
%   function of its small tridiagonal projection. f is a scalar function
%   handle accepting a vector of eigenvalues, for example @(x) exp(-2*x).
%
%   [y,history] also returns the approximation at each dimension, starting
%   at dimension one. Invariant-subspace breakdown shortens the history.
%   [y,history,V,T,beta] additionally returns the Lanczos data, for use by
%   the error estimators. No reference solution or plotting code is needed.
%
%   References:
%   V. Druskin and L. Knizhnerman, Two polynomial methods of calculating
%      functions of symmetric matrices, USSR Comput. Math. Math. Phys.,
%      29 (1989), pp. 112-121.

[V, T, beta] = lanczos(A, b, numberOfSteps);
count = size(T, 1);
if nargout > 1
    history = zeros(length(b), count);
    dimensions = 1:count;
else
    dimensions = count;
end

for dimension = dimensions
    [eigenvectors, eigenvalues] = eig(T(1:dimension, 1:dimension), 'vector');
    coefficients = f(eigenvalues) .* eigenvectors(1, :)';
    projectedAction = eigenvectors * coefficients;
    y = norm(b) * V(:, 1:dimension) * projectedAction;
    if nargout > 1
        history(:, dimension) = y;
    end
end
end
