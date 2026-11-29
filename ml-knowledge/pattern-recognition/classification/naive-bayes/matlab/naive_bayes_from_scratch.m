function model = naive_bayes_from_scratch(X, y, varianceFloor)
%NAIVE_BAYES_FROM_SCRATCH Fit Gaussian Naive Bayes with log probabilities.
% X is n-by-d and y contains n class labels. No toolbox is required.
if nargin < 3 || isempty(varianceFloor), varianceFloor = 1e-9; end
if size(X,1) ~= numel(y) || isempty(X) || any(~isfinite(X(:)))
    error('X must be finite, nonempty, and have one row per label.');
end
y = y(:);
[model.classes,~,yi] = unique(y,'stable');
K = numel(model.classes); d = size(X,2);
model.mean = zeros(K,d); model.variance = zeros(K,d); model.logPrior = zeros(K,1);
globalVariance = var(X,1,1);
floorValue = varianceFloor * max(max(globalVariance),1);
for k = 1:K
    Xk = X(yi==k,:);
    model.mean(k,:) = mean(Xk,1);
    model.variance(k,:) = max(var(Xk,1,1),floorValue);
    model.logPrior(k) = log(size(Xk,1)/size(X,1));
end
model.nFeatures = d;
end

function [labels, logPosterior] = naive_bayes_predict(model, X)
%NAIVE_BAYES_PREDICT Predict labels and normalized class log probabilities.
if size(X,2) ~= model.nFeatures || any(~isfinite(X(:)))
    error('X must be finite and match the fitted feature count.');
end
n = size(X,1); K = numel(model.classes); score = zeros(n,K);
for k = 1:K
    delta = X - model.mean(k,:);
    score(:,k) = model.logPrior(k) - 0.5*sum(log(2*pi*model.variance(k,:)) + ...
        delta.^2 ./ model.variance(k,:),2);
end
m = max(score,[],2);
logPosterior = score - (m + log(sum(exp(score-m),2)));
[~,idx] = max(score,[],2);
labels = model.classes(idx);
end

