function differences = iterate_difference(history, delay)
%ITERATE_DIFFERENCE Forward differences norm(y_{m+delay}-y_m).
%   differences = iterate_difference(history,d) uses approximation vectors
%   stored as columns, starting at dimension one. The last d entries are
%   NaN because the required later iterates are unavailable.
%
%   References:
%   K. Bergermann, M. Fasi, S. Gaudreault, X. Liu, K. Lund, S. Pozza, and
%      M. Schweitzer, Computing the action of matrix functions, preprint,
%      Section 5.2.1.

count = size(history, 2);
differences = nan(count, 1);
available = max(0, count - delay);
if available > 0
    differences(1:available) = vecnorm( ...
        history(:, delay+1:count) - history(:, 1:available)).';
end
end
