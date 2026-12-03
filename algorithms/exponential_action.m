function [y, history] = exponential_action(method, A, b, varargin)
%EXPONENTIAL_ACTION Prescribed approximations to exp(-time*A)*b.
%   y = exponential_action('taylor',A,b,t,m,s,mu) uses m-degree Taylor
%   stages, with s=1 and shift mu=0 if omitted.
%   y = exponential_action('chebyshev',A,b,t,m,[a,z]) uses a Chebyshev
%   expansion on a real spectral interval enclosing a Hermitian A.
%   y = exponential_action('leja',A,b,t,m,[a,z],clusters) uses Leja
%   interpolation; the optional two-row clusters matrix narrows its grid.
%
%   [y,history] returns degrees 0:m as columns. Column j+1 costs j
%   products for Chebyshev/Leja and s*j for Taylor. Requesting only y
%   avoids evaluating the lower Taylor degrees.
%
%   References:
%   A. H. Al-Mohy and N. J. Higham, Computing the action of the matrix
%      exponential, with an application to exponential integrators,
%      SIAM J. Sci. Comput., 33 (2011), pp. 488-511.
%   V. Druskin and L. Knizhnerman, Two polynomial methods of calculating
%      functions of symmetric matrices, USSR Comput. Math. Math. Phys.,
%      29 (1989), pp. 112-121.
%   M. Caliari, P. Kandolf, A. Ostermann, and S. Rainer, The Leja method
%      revisited: Backward error analysis for the matrix exponential,
%      SIAM J. Sci. Comput., 38 (2016), pp. A1639-A1661.
%   K. Bergermann, M. Fasi, S. Gaudreault, X. Liu, K. Lund, S. Pozza, and
%      M. Schweitzer, Computing the action of matrix functions, preprint,
%      Section 4.1.6.

switch method
    case 'taylor'
        action = @exponential_taylor;
    case 'chebyshev'
        action = @exponential_chebyshev;
    case 'leja'
        action = @exponential_leja;
    otherwise
        error('Unknown exponential method: %s.', method);
end
if nargout > 1
    [y, history] = action(A, b, varargin{:});
else
    y = action(A, b, varargin{:});
end
end

function [y, history] = exponential_taylor(A, b, time, degree, stages, shift)
%EXPONENTIAL_TAYLOR Approximate exp(-time*A)*b by shifted Taylor stages.
%   y = exponential_taylor(A,b,t,m,s,mu) applies the degree-m Taylor
%   polynomial for exp(-t*(A-mu*I)/s) a total of s times, then multiplies
%   by exp(-t*mu). The work is s*m matrix-vector products.
%   With four inputs, s=1 and mu=0. No symmetry assumption on A is needed.
%
%   [y,history] also evaluates degrees 0,...,m independently. Column j+1
%   uses s*j products. With one output, only the specified degree is evaluated.

if nargin < 5
    stages = 1;
end
if nargin < 6
    shift = 0;
end
stageMatrix = -(time / stages) * (A - shift * speye(size(A, 1)));
scalarShift = exp(-time * shift);
if nargout > 1
    history = zeros(length(b), degree + 1);
    degrees = 0:degree;
else
    degrees = degree;
end

for currentDegree = degrees
    approximation = b;
    for stage = 1:stages
        term = approximation;
        stageSum = approximation;
        for order = 1:currentDegree
            term = (stageMatrix * term) / order;
            stageSum = stageSum + term;
        end
        approximation = stageSum;
    end
    y = scalarShift * approximation;
    if nargout > 1
        history(:, currentDegree + 1) = y;
    end
end
end

function [y, history] = exponential_chebyshev(A, b, time, degree, interval)
%EXPONENTIAL_CHEBYSHEV Approximate exp(-time*A)*b on a real spectral interval.
%   y = exponential_chebyshev(A,b,t,m,[a,z]) truncates the Chebyshev
%   expansion at degree m. A is Hermitian with spectrum in [a,z], and t>=0.
%   [y,history] returns degrees 0,...,m as columns. Degree j costs j products.

midpoint = mean(interval);
radius = max(diff(interval) / 2, eps(interval(2)));
C = (A - midpoint * speye(size(A, 1))) / radius;
scaledTime = time * radius;
orders = (0:degree).';

% Scaled besseli returns exp(-scaledTime)*I_j(scaledTime).
coefficients = 2 * exp(-time * interval(1)) ...
    * (-1).^orders .* besseli(orders, scaledTime, 1);
coefficients(1) = coefficients(1) / 2;

previousVector = b;
y = coefficients(1) * b;
if nargout > 1
    history = zeros(length(b), degree + 1);
    history(:, 1) = y;
end
if degree == 0
    return
end

currentVector = C * b;
y = y + coefficients(2) * currentVector;
if nargout > 1
    history(:, 2) = y;
end
for order = 2:degree
    nextVector = 2 * (C * currentVector) - previousVector;
    y = y + coefficients(order + 1) * nextVector;
    if nargout > 1
        history(:, order + 1) = y;
    end
    previousVector = currentVector;
    currentVector = nextVector;
end
end

function [y, history] = exponential_leja(A, b, time, degree, interval, clusters)
%EXPONENTIAL_LEJA Approximate exp(-time*A)*b by Newton-Leja interpolation.
%   y = exponential_leja(A,b,t,m,[a,z]) constructs Leja points and divided
%   differences, then evaluates the degree-m interpolant. A is Hermitian
%   with spectrum in [a,z]. [y,history] returns degrees 0,...,m as columns.
%
%   An optional two-row matrix [a1,z1; a2,z2] restricts the interpolation
%   grid to two spectral clusters. The full grid has 10001 points; each
%   cluster has 5000. These grid sizes are fixed for the survey examples.

midpoint = mean(interval);
radius = max(diff(interval) / 2, eps(interval(2)));
C = (A - midpoint * speye(size(A, 1))) / radius;
if nargin < 6 || isempty(clusters)
    grid = linspace(-1, 1, 10001).';
else
    leftGrid = linspace(clusters(1, 1), clusters(1, 2), 5000);
    rightGrid = linspace(clusters(2, 1), clusters(2, 2), 5000);
    grid = ([leftGrid, rightGrid].' - midpoint) / radius;
end

% Greedily maximize products of distances to the previously chosen points.
scores = ones(size(grid));
nodes = zeros(degree + 1, 1);
for point = 1:degree+1
    [~, index] = max(scores);
    nodes(point) = grid(index);
    scores = scores .* abs(grid - nodes(point));
end

% Opitz's formula gives the divided differences in the first row of the
% exponential of a small bidiagonal matrix, avoiding subtractive differences.
bidiagonal = diag(nodes) + diag(ones(degree, 1), 1);
dividedDifferences = expm(-(time * radius) * bidiagonal);
coefficients = exp(-time * midpoint) * dividedDifferences(1, :);

newtonVector = b;
y = coefficients(1) * b;
if nargout > 1
    history = zeros(length(b), degree + 1);
    history(:, 1) = y;
end
for order = 1:degree
    newtonVector = C * newtonVector - nodes(order) * newtonVector;
    y = y + coefficients(order + 1) * newtonVector;
    if nargout > 1
        history(:, order + 1) = y;
    end
end
end
