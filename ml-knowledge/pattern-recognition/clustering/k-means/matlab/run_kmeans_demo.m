% Reproducible example comparing built-in and from-scratch K-means.
clear; close all; clc;
rng(42, 'twister');
X = [randn(100, 2) + [2, 2]; ...
     randn(100, 2) + [-2, -2]; ...
     randn(100, 2) + [2, -2]];

K = 3;
[labelsManual, centersManual, infoManual] = kmeans_clustering(X, K, 300, 1e-6, 42);
[labelsLibrary, centersLibrary, infoLibrary] = kmeans_library(X, K, 300, 10, 42);
fprintf('From scratch: inertia %.3f | iterations %d | converged %d\n', ...
    infoManual.inertia, infoManual.iterations, infoManual.converged);
fprintf('MATLAB kmeans: inertia %.3f | replicates %d\n', ...
    infoLibrary.inertia, infoLibrary.replicates);

figure('Name', 'K-means comparison', 'Color', 'w');
tiledlayout(1, 2);
nexttile; plotClusters(X, labelsManual, centersManual, K, 'Lloyd implementation from scratch');
nexttile; plotClusters(X, labelsLibrary, centersLibrary, K, 'MATLAB kmeans library');

function plotClusters(X, labels, centers, K, caption)
    hold on;
    colors = lines(K);
    handles = gobjects(K + 1, 1);
    for k = 1:K
        handles(k) = scatter(X(labels == k, 1), X(labels == k, 2), 24, colors(k, :), 'filled');
    end
    handles(K + 1) = plot(centers(:, 1), centers(:, 2), 'kx', 'MarkerSize', 12, 'LineWidth', 2.5);
    title(caption); xlabel('X1'); ylabel('X2'); grid on; axis equal;
    legend(handles, {'Cluster 1', 'Cluster 2', 'Cluster 3', 'Centroids'}, 'Location', 'best');
    hold off;
end
