function [V, H, K, selectedPoles] = rational_arnoldi(A, b, poles, maxDimension)
%RATIONAL_ARNOLDI Build a rational Krylov basis and its Arnoldi pencil.
%   [V,H,K] = rational_arnoldi(A,b,poles) uses one pole per basis extension.
%   Starting from b/norm(b), p poles give at most p+1 orthonormal columns.
%   Finite poles use (A-xi*I)\v; Inf uses A*v. Zero poles are allowed when
%   A is invertible. A may be non-Hermitian, sparse, full, real, or complex.
%
%   The returned pencil satisfies A*V*K = V*H. Without breakdown, H and K
%   have p+1 rows and p columns. The recurrence terminates early when no
%   independent direction remains. Finite poles must avoid spectrum(A).
%
%   For Hermitian A, rational_arnoldi(A,b,choosePole,m) selects poles while
%   growing the basis. The function handle choosePole(ritzValues,usedPoles)
%   receives the current projected eigenvalues and previously used poles.
%   The fourth output records attempted poles, including terminal breakdown.
%
%   References:
%   S. Guettel, Rational Krylov approximation of matrix functions:
%      Numerical methods and optimal pole selection, GAMM-Mitt., 36
%      (2013), pp. 8-31.

assert(norm(b) > 0, 'b must be nonzero.');
adaptive = isa(poles, 'function_handle');
if adaptive
    assert(nargin == 4 && maxDimension >= 1, 'Supply the target dimension.');
    assert(norm(A-A', 'fro') <= 1e-12*norm(A, 'fro'), ...
        'Adaptive selection here assumes Hermitian A.');
    extensions = min(maxDimension, size(A, 1)) - 1;
else
    extensions = min(numel(poles), size(A, 1) - 1);
end
V = zeros(length(b), extensions + 1);
V(:, 1) = b / norm(b);
H = zeros(extensions + 1, extensions);
K = zeros(extensions + 1, extensions);
identity = speye(size(A, 1));
selectedPoles = zeros(1, extensions);

for step = 1:extensions
    currentBasis = V(:, 1:step);
    if adaptive
        projectedMatrix = currentBasis' * (A * currentBasis);
        ritzValues = eig((projectedMatrix + projectedMatrix') / 2);
        pole = poles(ritzValues, selectedPoles(1:step-1));
    else
        pole = poles(step);
    end
    selectedPoles(step) = pole;
    if isinf(pole)
        candidate = A * V(:, step);
    else
        candidate = (A - pole * identity) \ V(:, step);
    end
    originalNorm = norm(candidate);
    coefficients = zeros(step + 1, 1);

    % Accumulate both passes so the pencil records the same recurrence.
    for pass = 1:2
        correction = currentBasis' * candidate;
        candidate = candidate - currentBasis * correction;
        coefficients(1:step) = coefficients(1:step) + correction;
    end
    coefficients(end) = norm(candidate);
    breakdown = coefficients(end) <= 20 * eps * originalNorm;
    if breakdown
        coefficients(end) = 0;
    else
        V(:, step + 1) = candidate / coefficients(end);
    end

    unitVector = zeros(step + 1, 1);
    unitVector(step) = 1;
    if isinf(pole)
        % A*v_j = V*h_j.
        H(1:step+1, step) = coefficients;
        K(1:step+1, step) = unitVector;
    else
        % (A-xi*I)*V*h_j = v_j, hence A*V*h_j = V*(e_j+xi*h_j).
        H(1:step+1, step) = unitVector + pole * coefficients;
        K(1:step+1, step) = coefficients;
    end
    if breakdown
        V = V(:, 1:step);
        H = H(1:step, 1:step);
        K = K(1:step, 1:step);
        selectedPoles = selectedPoles(1:step);
        break
    end
end
end
