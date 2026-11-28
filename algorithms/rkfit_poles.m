    function [poles, misfits, bestMisfit] = rkfit_poles(F, A, b, initialPoles, options)
%RKFIT_POLES Optimize rational Krylov poles with RKFIT (diagonal type, k=0).
%   poles = rkfit_poles(F,A,b,initialPoles) runs the RKFIT iteration of
%   Berljafa--Guettel (Algorithm 2.1) for the problem
%
%       || F*b - r(A)*b ||_2 -> min,   r = p_m/q_m of type (m,m),
%
%   where m = numel(initialPoles). F is a matrix or a function handle
%   X -> F*X. A is a matrix (typically a diagonal surrogate of the spectrum).
%   Infinite poles are allowed. The returned poles are the roots of the
%   best denominator found, i.e. those with the smallest relative misfit.
%
%   Type (m,m) is the natural choice for rational Krylov: with m poles the
%   space Q_{m+1}(A,b,q_m) = {p_m(A) q_m(A)^(-1) b} has dimension m+1, so
%   the search space S and target space T in Algorithm 2.1 coincide.
%
%   options (struct, all fields optional):
%     maxIterations   RKFIT iterations (default 10)
%     tolerance       stop once the relative misfit is below this (1e-14)
%     infinityCutoff  finite poles larger than this in modulus are set
%                     to Inf, avoiding near-breakdown in rational Arnoldi
%                     (default 1e10 * norm(A,1))
%     excludedInterval  [lo,hi] on the real axis that must stay free of
%                     poles, e.g. the spectral interval of a Hermitian
%                     positive definite A (default [], no restriction).
%                     Relocated poles that are (nearly) real and lie in
%                     it are reflected to -|real part|, in the spirit of
%                     the stability flip of Section 6.1.
%     verbose         print the misfit history (default false)
%
%   [poles,misfits,bestMisfit] also returns the relative misfit at each
%   iteration (iteration 0 = initial poles) and the smallest one.
%
%   Requires rational_arnoldi.m from this folder; no RKToolbox needed.
%
%   References:
%   M. Berljafa and S. Guettel, The RKFIT algorithm for nonlinear rational
%      approximation, SIAM J. Sci. Comput., 39 (2017), pp. A2049-A2071.

if nargin < 5
    options = struct();
end
maxIterations = get_option(options, 'maxIterations', 10);
tolerance = get_option(options, 'tolerance', 1e-14);
infinityCutoff = get_option(options, 'infinityCutoff', 1e10 * norm(A, 1));
excludedInterval = get_option(options, 'excludedInterval', []);
verbose = get_option(options, 'verbose', false);

if isa(F, 'function_handle')
    applyF = F;
else
    applyF = @(X) F * X;
end

poles = initialPoles(:).';
m = numel(poles);
Fb = applyF(b);
normFb = norm(Fb);
realProblem = isreal(A) && isreal(b) && isreal(Fb);

misfits = nan(1, maxIterations + 1);
bestMisfit = Inf;
bestPoles = poles;

for iteration = 0:maxIterations
    % Line 3: orthonormal basis of S = Q_{m+1}(A,b,q_m) and its pencil,
    % A*V*K = V*H with (m+1)-by-m upper Hessenberg (H,K).
    [V, H, K] = rational_arnoldi(A, b, poles);
    if size(V, 2) < m + 1
        % Breakdown: the surrogate cannot support this many poles.
        warning('rkfit_poles:breakdown', ...
            'Rational Arnoldi broke down at dimension %d; keeping best poles.', size(V, 2));
        break
    end

    % Line 9 / (2.6): least-squares approximant from T = S and its misfit.
    residual = Fb - V * (V' * Fb);
    misfits(iteration + 1) = norm(residual) / normFb;
    if verbose
        fprintf('RKFIT iteration %2d: relative misfit %.3e\n', ...
            iteration, misfits(iteration + 1));
    end
    if misfits(iteration + 1) < bestMisfit
        bestMisfit = misfits(iteration + 1);
        bestPoles = poles;
    end
    if misfits(iteration + 1) <= tolerance || iteration == maxIterations
        break
    end

    % Line 5 / (2.4): S = (I - V*V') * F * V. With k = 0, T = S.
    FV = applyF(V);
    S = FV - V * (V' * FV);
    [~, ~, W] = svd(S, 0);
    c = W(:, end);   % right singular vector of the smallest singular value

    % Lines 6-7 / (2.5): roots of the new denominator are the eigenvalues
    % of the m-by-m pencil ([0 I]Q'H, [0 I]Q'K), with Q unitary, Q*e1 ~ c.
    [Q, ~] = qr(c);
    newPoles = eig(Q(:, 2:end)' * H, Q(:, 2:end)' * K);
    poles = clean_poles(newPoles, realProblem, infinityCutoff, excludedInterval);
end

poles = bestPoles;
misfits = misfits(~isnan(misfits));
end

function poles = clean_poles(poles, realProblem, infinityCutoff, excludedInterval)
% Map NaN and huge eigenvalues to Inf and remove spurious imaginary
% parts that roundoff introduces for real data (Section 4.3).
poles = poles(:).';
poles(isnan(poles) | abs(poles) > infinityCutoff) = Inf;
if realProblem
    finite = isfinite(poles);
    nearlyReal = finite & abs(imag(poles)) <= 1e-12 * abs(poles);
    poles(nearlyReal) = real(poles(nearlyReal));
end

% Poles on the spectrum make the shifted solves singular. When the misfit
% is near roundoff, superfluous poles (pole-zero doublets) can land there.
% Reflect (nearly) real poles inside the excluded interval to the negative
% real axis, where they are harmless for a positive spectrum.
if ~isempty(excludedInterval)
    finite = isfinite(poles);
    onAxis = finite & abs(imag(poles)) <= 1e-6 * abs(poles);
    inside = onAxis & real(poles) >= excludedInterval(1) ...
        & real(poles) <= excludedInterval(2);
    poles(inside) = -abs(real(poles(inside)));
end
end

function value = get_option(options, name, default)
if isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
else
    value = default;
end
end
