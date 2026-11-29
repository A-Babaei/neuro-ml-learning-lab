% Reproducible, self-contained example for weighted KNN classification.
clear; close all; clc;
rng(17, 'twister');
centers = [-1.5, -0.5; 1.5, -0.5; 0, 1.5];
Xtrain = [randn(50, 2) * 0.65 + centers(1, :); ...
          randn(50, 2) * 0.65 + centers(2, :); ...
          randn(50, 2) * 0.65 + centers(3, :)];
ytrain = [ones(50, 1); 2 * ones(50, 1); 3 * ones(50, 1)];
Xtest = [0.8, 0];

methods = {@knn_classify, @wknn_classify, @dwknn_classify};
methodNames = {'KNN', 'WKNN', 'DWKNN'};
for m = 1:numel(methods)
    [predicted, scores, classes, neighbors] = methods{m}( ...
        Xtrain, ytrain, Xtest, 15, 'euclidean', 5);
    fprintf('%s predicted class: %g\n', methodNames{m}, predicted(1));
    disp(table(classes, scores', 'VariableNames', {'Class', 'VoteScore'}));
    fprintf('Neighbor training rows: '); fprintf('%d ', neighbors(1, :)); fprintf('\n');
end

figure('Name', 'Weighted KNN', 'Color', 'w');
hold on;
colors = lines(3);
handles = gobjects(4, 1);
for classId = 1:3
    handles(classId) = scatter(Xtrain(ytrain == classId, 1), Xtrain(ytrain == classId, 2), ...
        28, colors(classId, :), 'filled');
end
handles(4) = plot(Xtest(1), Xtest(2), 'rx', 'MarkerSize', 14, 'LineWidth', 3);
title('Weighted K-nearest neighbors'); xlabel('Feature 1'); ylabel('Feature 2');
grid on; legend(handles, {'Class 1', 'Class 2', 'Class 3', 'Query'}, 'Location', 'best');
hold off;
