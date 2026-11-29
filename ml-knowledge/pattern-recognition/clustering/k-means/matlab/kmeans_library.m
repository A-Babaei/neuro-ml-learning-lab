function [labels, centroids, info] = kmeans_library(X, K, maxIters, nInit, seed)
%KMEANS_LIBRARY K-means using MATLAB's Statistics and Machine Learning Toolbox.
%   X is N-by-D; labels use MATLAB's one-based cluster IDs.
%   [labels, centroids, info] = kmeans_library(X,K,maxIters,nInit,seed)
%   Uses built-in kmeans with K-means++ starts and multiple replicates.

    if nargin < 3 || isempty(maxIters), maxIters = 300; end
    if nargin < 4 || isempty(nInit), nInit = 10; end
    if nargin < 5 || isempty(seed), seed = 42; end
    validateattributes(X, {'numeric'}, {'2d','real','finite','nonempty'}, mfilename, 'X');
    validateattributes(K, {'numeric'}, {'scalar','integer','positive','<=',size(X,1)}, mfilename, 'K');
    validateattributes(maxIters, {'numeric'}, {'scalar','integer','positive'}, mfilename, 'maxIters');
    validateattributes(nInit, {'numeric'}, {'scalar','integer','positive'}, mfilename, 'nInit');
    validateattributes(seed, {'numeric'}, {'scalar','integer','nonnegative'}, mfilename, 'seed');

    previousRng = rng;
    cleanup = onCleanup(@() rng(previousRng)); %#ok<NASGU>
    rng(seed, 'twister');
    opts = statset('MaxIter', maxIters, 'Display', 'off');
    [labels, centroids, sumd] = kmeans(double(X), K, ...
        'Start', 'plus', 'Replicates', nInit, 'Options', opts);
    info = struct('iterations', NaN, 'converged', NaN, ...
        'inertia', sum(sumd), 'clusterSizes', accumarray(labels, 1, [K, 1]), ...
        'replicates', nInit, 'initialization', 'k-means++', ...
        'note', 'MATLAB kmeans does not expose selected-run iteration/convergence diagnostics.');
end
