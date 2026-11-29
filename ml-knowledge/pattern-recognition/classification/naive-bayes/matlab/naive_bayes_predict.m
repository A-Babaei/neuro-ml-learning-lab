function [labels, logPosterior] = naive_bayes_predict(model, X)
%NAIVE_BAYES_PREDICT Predict from naive_bayes_from_scratch model.
if size(X,2) ~= model.nFeatures || any(~isfinite(X(:)))
    error('X must be finite and match the fitted feature count.');
end
n=size(X,1); K=numel(model.classes); score=zeros(n,K);
for k=1:K
    delta=X-model.mean(k,:);
    score(:,k)=model.logPrior(k)-0.5*sum(log(2*pi*model.variance(k,:))+ ...
        delta.^2./model.variance(k,:),2);
end
m=max(score,[],2); logPosterior=score-(m+log(sum(exp(score-m),2)));
[~,idx]=max(score,[],2); labels=model.classes(idx);
end

