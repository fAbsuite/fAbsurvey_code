function [V, T, beta] = lanczos(A, b, numberOfSteps)
%LANCZOS Build a fully reorthogonalized Lanczos basis for Hermitian A.
%   [V,T,beta] = lanczos(A,b,m) starts with b/norm(b) and takes at most m
%   steps. T is the tridiagonal projection; beta(j) couples vectors j and
%   j+1. The vector b must be nonzero. Full and sparse matrices are supported.
%
%   If r=size(T,1), the relation is
%     A*V(:,1:r) = V(:,1:r)*T + beta(r)*V(:,r+1)*e_r'.
%   V includes the extra vector when beta(r)>0. On invariant-subspace
%   breakdown beta(r)=0 and V has only r columns, so the last term is absent.
%   Two passes of full reorthogonalization control loss of orthogonality.
%
%   References:
%   C. Lanczos, An iteration method for the solution of the eigenvalue
%      problem of linear differential and integral operators, J. Res.
%      Natl. Bur. Stand., 45 (1950), pp. 255-282.

assert(norm(b) > 0, 'b must be nonzero.');
numberOfSteps = min(numberOfSteps, size(A, 1));
breakdownTolerance = 20 * eps * norm(A, 1);
V = zeros(length(b), numberOfSteps + 1);
V(:, 1) = b / norm(b);
alpha = zeros(numberOfSteps, 1);
beta = zeros(numberOfSteps, 1);

for step = 1:numberOfSteps
    residual = A * V(:, step);
    if step > 1
        residual = residual - beta(step - 1) * V(:, step - 1);
    end
    alpha(step) = real(V(:, step)' * residual);
    residual = residual - alpha(step) * V(:, step);

    currentBasis = V(:, 1:step);
    for pass = 1:2
        residual = residual - currentBasis * (currentBasis' * residual);
    end

    beta(step) = norm(residual);
    if beta(step) <= breakdownTolerance
        beta(step) = 0;
        alpha = alpha(1:step);
        beta = beta(1:step);
        V = V(:, 1:step);
        break
    end
    V(:, step + 1) = residual / beta(step);
end

T = diag(alpha) + diag(beta(1:end-1), 1) + diag(beta(1:end-1), -1);
end
