function ax = paper_plot(layout, x, errors, labels, heading, xLabelText, yLimits)
%PAPER_PLOT Plot error curves in one figure panel.
%
% Each column of errors is one curve. NaN denotes an unavailable sample,
% for example an odd product count in the two-stage Taylor construction.

ax = nexttile(layout);
hold(ax, 'on');

colors = [
    0.00, 0.35, 0.65
    0.80, 0.28, 0.04
    0.48, 0.15, 0.55
    0.10, 0.48, 0.27
    0.65, 0.08, 0.12
    0.30, 0.30, 0.30
    0.55, 0.38, 0.05
];
styles = {'-', '--', '-.', ':', '--', '-.', ':'};

for curve = 1:size(errors, 2)
    available = isfinite(errors(:, curve));

    semilogy(ax, x(available), errors(available, curve), styles{curve}, ...
        'Color', colors(curve, :), ...
        'LineWidth', 1.15, ...
        'DisplayName', labels{curve});
end

set(ax, 'YScale', 'log', 'FontName', 'Times New Roman', 'FontSize', 8);
set(ax, 'XMinorGrid', 'off', 'YMinorGrid', 'off');

grid(ax, 'on');
box(ax, 'on');
ylim(ax, yLimits);

if min(x) < max(x)
    xlim(ax, [min(x), max(x)]);
else
    xlim(ax, [0, max(x) + 1]);
end

tickValues = 10.^(-16:4:4);
yticks(ax, tickValues(tickValues >= yLimits(1) & tickValues <= yLimits(2)));

xlabel(ax, xLabelText);
ylabel(ax, 'Absolute Euclidean error');
title(ax, heading, 'FontWeight', 'normal', 'FontSize', 9);

% Put legends outside the axes so they do not hide convergence curves.
legend(ax, 'Location', 'southoutside', 'NumColumns', 2, ...
    'FontSize', 7, 'Box', 'off');
end
