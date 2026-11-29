function [predictions, scores, classes, neighborIdx] = weighted_knn_classify( ...
    Xtrain, ytrain, Xtest, k, metric, weighting, sigma, minkowskiP)
%WEIGHTED_KNN_CLASSIFY Classify rows of Xtest using distance-weighted KNN.
%   Xtrain is N-by-D, ytrain has N labels, and Xtest is M-by-D.
%   Supported metrics: euclidean, manhattan, chebyshev, minkowski,
%   cosine, correlation. Weighting is uniform, inverse, gaussian, or dudani.
%   Exact matches vote equally among themselves and exclude nonmatches.
%
%   [predictions,scores,classes,neighborIdx] = weighted_knn_classify(...)
%   Scores are M-by-C and normalized per query. Neighbor indices refer to
%   rows of Xtrain. Requires base MATLAB only.

    if nargin < 4 || isempty(k), k = 5; end
    if nargin < 5 || isempty(metric), metric = 'euclidean'; end
    if nargin < 6 || isempty(weighting), weighting = 'inverse'; end
    if nargin < 7 || isempty(sigma), sigma = 1; end
    if nargin < 8 || isempty(minkowskiP), minkowskiP = 5; end

    validateattributes(Xtrain, {'numeric'}, {'2d','real','finite','nonempty'}, mfilename, 'Xtrain');
    validateattributes(Xtest, {'numeric'}, {'2d','real','finite'}, mfilename, 'Xtest');
    if size(Xtrain, 2) ~= size(Xtest, 2)
        error('Xtrain and Xtest must have the same number of feature columns.');
    end
    ytrain = ytrain(:);
    if numel(ytrain) ~= size(Xtrain, 1)
        error('Provide exactly one training label per row of Xtrain.');
    end
    validateattributes(k, {'numeric'}, {'scalar','integer','positive','<=',size(Xtrain,1)}, mfilename, 'k');
    validateattributes(sigma, {'numeric'}, {'scalar','real','finite','positive'}, mfilename, 'sigma');
    validateattributes(minkowskiP, {'numeric'}, {'scalar','real','finite','positive'}, mfilename, 'minkowskiP');
    metric = lower(string(metric));
    weighting = lower(string(weighting));
    validMetrics = ["euclidean", "manhattan", "chebyshev", "minkowski", "cosine", "correlation"];
    if ~any(metric == validMetrics), error('Unsupported distance metric: %s', metric); end
    validWeights = ["uniform", "inverse", "gaussian", "dudani"];
    if ~any(weighting == validWeights), error('Unsupported weighting rule: %s', weighting); end

    Xtrain = double(Xtrain);
    Xtest = double(Xtest);
    classes = unique(ytrain);
    nTest = size(Xtest, 1);
    nClasses = numel(classes);
    scores = zeros(nTest, nClasses);
    neighborIdx = zeros(nTest, k);
    predictions = repmat(ytrain(1), nTest, 1);

    for q = 1:nTest
        distances = rowDistances(Xtest(q, :), Xtrain, metric, minkowskiP);
        [~, order] = sortrows([distances, (1:size(Xtrain,1))'], [1 2]);
        idx = order(1:k);
        d = distances(idx);
        neighborIdx(q, :) = idx';

        exact = (d == 0);
        if weighting == "uniform"
            weights = ones(size(d)) / numel(d);
        elseif weighting == "inverse" && any(exact)
            weights = double(exact) / sum(exact);
        elseif weighting == "inverse"
            weights = 1 ./ d;
            weights = weights / sum(weights);
        elseif weighting == "gaussian"
            weights = exp(-0.5 * (d ./ sigma).^2);
            if sum(weights) == 0 || ~all(isfinite(weights))
                weights = ones(size(d)) / numel(d);
            else
                weights = weights / sum(weights);
            end
        else % Dudani linear distance weighting over the selected k neighbors.
            span = d(end) - d(1);
            if span == 0
                weights = ones(size(d)) / numel(d);
            else
                weights = (d(end) - d) / span;
                weights = weights / sum(weights);
            end
        end

        for c = 1:nClasses
            scores(q, c) = sum(weights(ytrain(idx) == classes(c)));
        end
        [~, bestClass] = max(scores(q, :));
        predictions(q) = classes(bestClass);
    end
end

function distances = rowDistances(query, rows, metric, p)
    delta = rows - query;
    switch metric
        case "euclidean"
            distances = sqrt(sum(delta.^2, 2));
        case "manhattan"
            distances = sum(abs(delta), 2);
        case "chebyshev"
            distances = max(abs(delta), [], 2);
        case "minkowski"
            distances = sum(abs(delta).^p, 2).^(1/p);
        case "cosine"
            denominator = vecnorm(rows, 2, 2) .* norm(query);
            similarity = zeros(size(rows, 1), 1);
            valid = denominator > 0;
            similarity(valid) = (rows(valid, :) * query') ./ denominator(valid);
            distances = min(max(1 - similarity, 0), 2);
        case "correlation"
            centeredRows = rows - mean(rows, 2);
            centeredQuery = query - mean(query);
            denominator = vecnorm(centeredRows, 2, 2) .* norm(centeredQuery);
            correlation = zeros(size(rows, 1), 1);
            valid = denominator > 0;
            correlation(valid) = (centeredRows(valid, :) * centeredQuery') ./ denominator(valid);
            distances = min(max(1 - correlation, 0), 2);
    end
end
