function model = gaussian_bayes_qda_from_scratch(X,y,shrinkage)
%GAUSSIAN_BAYES_QDA_FROM_SCRATCH Full-covariance Gaussian Bayes (QDA).
% This is the model family used by the supplied NaveBayes.m course script;
% it is not Naive Bayes because it models feature covariance within class.
if nargin < 3, shrinkage = 1e-6; end
y = y(:); [model.classes,~,yi] = unique(y,'stable');
K = numel(model.classes); d = size(X,2);
model.mean = zeros(K,d); model.covariance = zeros(d,d,K); model.logPrior = zeros(K,1);
for k = 1:K
    Xk = X(yi==k,:); model.mean(k,:) = mean(Xk,1);
    S = cov(Xk,1); scale = max(trace(S)/d,1);
    model.covariance(:,:,k) = (1-shrinkage)*S + shrinkage*scale*eye(d);
    model.logPrior(k) = log(size(Xk,1)/size(X,1));
end
end

function [labels,logPosterior] = gaussian_bayes_qda_predict(model,X)
% Score full Gaussian class-conditionals using Cholesky solves (no inv/det).
n = size(X,1); K = numel(model.classes); d = size(X,2); score = zeros(n,K);
for k = 1:K
    L = chol(model.covariance(:,:,k),'lower');
    delta = (X-model.mean(k,:))'; z = L\delta;
    logdet = 2*sum(log(diag(L)));
    score(:,k) = model.logPrior(k) - 0.5*(d*log(2*pi)+logdet+sum(z.^2,1)');
end
m=max(score,[],2); logPosterior=score-(m+log(sum(exp(score-m),2)));
[~,idx]=max(score,[],2); labels=model.classes(idx);
end

