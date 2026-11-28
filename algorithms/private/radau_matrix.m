function R = radau_matrix(J, nextCoefficient, spectralMinimum)
% Extend the Gauss Jacobi matrix so the known lower endpoint is a node.
% If the auxiliary process has terminated, its Gauss rule is already exact.
%
%   References:
%   A. Frommer, K. Kahl, Th. Lippert, and H. Rittich, 2-norm error bounds
%      and estimates for Lanczos approximations to linear systems and
%      rational matrix functions, SIAM J. Matrix Anal. Appl., 34 (2013),
%      pp. 1046-1065, Theorem 3.1(ii).

if nextCoefficient == 0
    R = J;
    return
end

numberOfNodes = size(J, 1);
lastVector = zeros(numberOfNodes, 1);
lastVector(end) = 1;

correction = lastVector' * ...
    ((J - spectralMinimum * eye(numberOfNodes)) \ lastVector);
lastDiagonal = spectralMinimum + nextCoefficient^2 * correction;

R = [
    J, nextCoefficient * lastVector
    nextCoefficient * lastVector', lastDiagonal
];
end
