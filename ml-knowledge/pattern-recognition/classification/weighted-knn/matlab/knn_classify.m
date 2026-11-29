function [predictions, scores, classes, neighborIdx] = knn_classify( ...
    Xtrain, ytrain, Xtest, k, metric, minkowskiP)
%KNN_CLASSIFY Standalone uniform-vote K-nearest-neighbor classifier.
%   Rows are observations and columns are features. Each of the k nearest
%   training rows contributes one equal vote. Supports numeric, string, or
%   categorical labels and six distance choices. Requires base MATLAB only.

    if nargin < 4 || isempty(k), k = 5; end
    if nargin < 5 || isempty(metric), metric = 'euclidean'; end
    if nargin < 6 || isempty(minkowskiP), minkowskiP = 5; end
    validateInputs(Xtrain, ytrain, Xtest, k, minkowskiP);
    Xtrain = double(Xtrain); Xtest = double(Xtest); ytrain = ytrain(:);
    metric = lower(string(metric));
    classes = unique(ytrain);
    nTest = size(Xtest, 1); nTrain = size(Xtrain, 1); nClasses = numel(classes);
    scores = zeros(nTest, nClasses); neighborIdx = zeros(nTest, k);
    predictions = repmat(ytrain(1), nTest, 1);

    for q = 1:nTest
        distances = knnDistances(Xtest(q, :), Xtrain, metric, minkowskiP);
        [~, order] = sortrows([distances, (1:nTrain)'], [1, 2]);
        idx = order(1:k); neighborIdx(q, :) = idx';
        neighborLabels = ytrain(idx);
        for c = 1:nClasses
            scores(q, c) = sum(neighborLabels == classes(c)) / k;
        end
        [~, winner] = max(scores(q, :));
        predictions(q) = classes(winner);
    end
end

function validateInputs(Xtrain, ytrain, Xtest, k, p)
    validateattributes(Xtrain, {'numeric'}, {'2d','real','finite','nonempty'});
    validateattributes(Xtest, {'numeric'}, {'2d','real','finite'});
    if size(Xtrain, 2) ~= size(Xtest, 2), error('Train/test feature counts must match.'); end
    if numel(ytrain) ~= size(Xtrain, 1), error('Provide one label per training row.'); end
    validateattributes(k, {'numeric'}, {'scalar','integer','positive','<=',size(Xtrain,1)});
    validateattributes(p, {'numeric'}, {'scalar','real','finite','positive'});
end

function d = knnDistances(query, rows, metric, p)
    delta = rows - query;
    switch metric
        case "euclidean", d = sqrt(sum(delta.^2, 2));
        case "manhattan", d = sum(abs(delta), 2);
        case "chebyshev", d = max(abs(delta), [], 2);
        case "minkowski", d = sum(abs(delta).^p, 2).^(1/p);
        case "cosine"
            denominator = vecnorm(rows, 2, 2) .* norm(query);
            similarity = zeros(size(rows, 1), 1); valid = denominator > 0;
            similarity(valid) = (rows(valid, :) * query') ./ denominator(valid);
            d = min(max(1 - similarity, 0), 2);
        case "correlation"
            centeredRows = rows - mean(rows, 2); centeredQuery = query - mean(query);
            denominator = vecnorm(centeredRows, 2, 2) .* norm(centeredQuery);
            correlation = zeros(size(rows, 1), 1); valid = denominator > 0;
            correlation(valid) = (centeredRows(valid, :) * centeredQuery') ./ denominator(valid);
            d = min(max(1 - correlation, 0), 2);
        otherwise, error('Unsupported distance metric: %s', metric);
    end
end
