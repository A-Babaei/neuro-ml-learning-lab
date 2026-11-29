% Reproducible version of the supplied three-cloud K-means example.
clear; close all; clc;
rng(42, 'twister');
X = [randn(100, 2) + [2, 2]; ...
     randn(100, 2) + [-2, -2]; ...
     randn(100, 2) + [2, -2]];

K = 3;
[labels, centroids, info] = kmeans_clustering(X, K, 300, 1e-6, 42);
fprintf('Converged: %d | Iterations: %d | Inertia: %.3f\n', ...
    info.converged, info.iterations, info.inertia);
disp('Cluster sizes:'); disp(info.clusterSizes');

figure('Name', 'K-means clustering', 'Color', 'w');
hold on;
colors = lines(K);
handles = gobjects(K + 1, 1);
for k = 1:K
    handles(k) = scatter(X(labels == k, 1), X(labels == k, 2), 30, colors(k, :), 'filled');
end
handles(K + 1) = plot(centroids(:, 1), centroids(:, 2), 'kx', 'MarkerSize', 14, 'LineWidth', 3);
title('K-means clustering'); xlabel('X1'); ylabel('X2'); grid on; axis equal;
legend(handles, {'Cluster 1', 'Cluster 2', 'Cluster 3', 'Centroids'}, 'Location', 'best');
hold off;
