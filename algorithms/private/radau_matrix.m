function R = radau_matrix(J, nextCoefficient, spectralMinimum)
% Extend the Gauss Jacobi matrix so the known lower endpoint is a node.
% If the auxiliary process has terminated, its Gauss rule is already exact.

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
