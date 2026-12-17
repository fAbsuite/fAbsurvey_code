function save_figure(fig, name, data)
%SAVE_FIGURE Save a figure and its numerical tables in output/.
%
% Export vector PDF and PNG figures and write tab-separated numerical tables.

% The helper lives in private/, one level below the experiment directory.
experimentsDirectory = fileparts(fileparts(mfilename('fullpath')));
outputDirectory = fullfile(experimentsDirectory, 'output');

if ~isfolder(outputDirectory)
    mkdir(outputDirectory);
end

exportgraphics(fig, fullfile(outputDirectory, [name, '.pdf']), ...
    'ContentType', 'vector');
exportgraphics(fig, fullfile(outputDirectory, [name, '.png']), ...
    'Resolution', 180);

tableNames = fieldnames(data);

for tableIndex = 1:length(tableNames)
    tableName = tableNames{tableIndex};
    if endsWith(name, ['_', tableName])
        filename = [name, '.dat'];
    else
        filename = [name, '_', tableName, '.dat'];
    end

    writetable(data.(tableName), fullfile(outputDirectory, filename), ...
        'Delimiter', '\t');
end

fprintf('Saved %s\n', name);
end
