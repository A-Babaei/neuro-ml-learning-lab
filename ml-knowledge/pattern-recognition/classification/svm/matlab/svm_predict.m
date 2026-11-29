function [labels, scores] = svm_predict(model, X)
%SVM_PREDICT Prediction for a model from linear_svm_from_scratch.
if size(X,2) ~= numel(model.coef) || any(~isfinite(X(:)))
    error('X must be finite and have the fitted feature count.');
end
scores = X*model.coef + model.intercept;
labels = ones(size(scores)); labels(scores < 0) = -1;
end

