function [labels,logPosterior] = gaussian_bayes_qda_predict(model,X)
%GAUSSIAN_BAYES_QDA_PREDICT Full-covariance Gaussian Bayes prediction.
n=size(X,1); K=numel(model.classes); d=size(X,2); score=zeros(n,K);
for k=1:K
    L=chol(model.covariance(:,:,k),'lower');
    delta=(X-model.mean(k,:))'; z=L\delta;
    logdet=2*sum(log(diag(L)));
    score(:,k)=model.logPrior(k)-0.5*(d*log(2*pi)+logdet+sum(z.^2,1)');
end
m=max(score,[],2); logPosterior=score-(m+log(sum(exp(score-m),2)));
[~,idx]=max(score,[],2); labels=model.classes(idx);
end

