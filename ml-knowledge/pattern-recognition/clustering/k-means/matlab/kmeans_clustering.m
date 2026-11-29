function [labels, centroids, info] = kmeans_clustering(X, K, maxIters, tol, seed)
%KMEANS_CLUSTERING K-means using Lloyd's assignment/update iterations.
%   X is N-by-D (observations by features). K must be in [1,N].
%   labels are one-based. Empty clusters are re-seeded at a far-away point.
%
%   [labels, centroids, info] = kmeans_clustering(X,K,maxIters,tol,seed)
%   Defaults: maxIters=300, tol=1e-6, seed=42.

    if nargin < 3 || isempty(maxIters), maxIters = 300; end
    if nargin < 4 || isempty(tol), tol = 1e-6; end
    if nargin < 5 || isempty(seed), seed = 42; end
    validateattributes(X, {'numeric'}, {'2d','real','finite','nonempty'}, mfilename, 'X');
    validateattributes(K, {'numeric'}, {'scalar','integer','positive','<=',size(X,1)}, mfilename, 'K');
    validateattributes(maxIters, {'numeric'}, {'scalar','integer','positive'}, mfilename, 'maxIters');
    validateattributes(tol, {'numeric'}, {'scalar','real','finite','nonnegative'}, mfilename, 'tol');
    validateattributes(seed, {'numeric'}, {'scalar','integer','nonnegative'}, mfilename, 'seed');

    X = double(X);
    [N, D] = size(X);
    previousRng = rng;
    cleanup = onCleanup(@() rng(previousRng)); %#ok<NASGU>
    rng(seed, 'twister');

    % Match the original example's simple random-observation initialization.
    centroids = X(randperm(N, K), :);
    labels = zeros(N, 1);
    converged = false;
    iteration = 0;

    for iteration = 1:maxIters
        oldCentroids = centroids;
        distances = squaredDistances(X, centroids);
        [~, labels] = min(distances, [], 2);

        for k = 1:K
            members = X(labels == k, :);
            if isempty(members)
                % Re-seed an empty cluster at the point least well represented.
                nearest = min(distances, [], 2);
                [~, farthestIndex] = max(nearest);
                centroids(k, :) = X(farthestIndex, :);
                distances(farthestIndex, :) = -inf;
            else
                centroids(k, :) = mean(members, 1);
            end
        end

        shift = max(abs(centroids(:) - oldCentroids(:)));
        if shift <= tol
            converged = true;
            break;
        end
    end

    finalDistances = squaredDistances(X, centroids);
    [~, labels] = min(finalDistances, [], 2);
    assigned = sub2ind([N, K], (1:N)', labels);
    info = struct('iterations', iteration, 'converged', converged, ...
        'inertia', sum(finalDistances(assigned)), 'clusterSizes', accumarray(labels, 1, [K, 1]));
end

function distances = squaredDistances(X, C)
    distances = sum(X.^2, 2) + sum(C.^2, 2)' - 2 * (X * C');
    distances = max(distances, 0); % Remove tiny negative round-off values.
end
