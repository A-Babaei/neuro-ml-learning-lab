% Reproducible Gaussian Naive Bayes and toolbox demonstration.
rng(2026);
mu1=[0 0]; mu2=[3 3]; Sigma=[1 .5; .5 6]; n=100;
X=[mvnrnd(mu1,Sigma,n); mvnrnd(mu2,Sigma,n)]; y=[zeros(n,1); ones(n,1)];
cv=cvpartition(y,'Holdout',.30);
Xtrain=X(training(cv),:); ytrain=y(training(cv));
Xtest=X(test(cv),:); ytest=y(test(cv));

% From scratch. This assumes conditionally independent Gaussian features.
model=naive_bayes_from_scratch(Xtrain,ytrain);
[pred,~]=naive_bayes_predict(model,Xtest);
fprintf('Scratch Gaussian NB held-out accuracy: %.3f\n',mean(pred==ytest));

% MATLAB library version (Statistics and Machine Learning Toolbox).
mdl=fitcnb(Xtrain,ytrain,'DistributionNames','normal');
libPred=predict(mdl,Xtest);
fprintf('fitcnb Gaussian NB held-out accuracy: %.3f\n',mean(libPred==ytest));

% Supplied course model: full covariance Gaussian Bayes / QDA, not NB.
qda=gaussian_bayes_qda_from_scratch(Xtrain,ytrain,1e-5);
[qdaPred,~]=gaussian_bayes_qda_predict(qda,Xtest);
fprintf('Full-covariance Gaussian Bayes held-out accuracy: %.3f\n',mean(qdaPred==ytest));

[x1,x2]=meshgrid(linspace(min(X(:,1))-1,max(X(:,1))+1,250), ...
    linspace(min(X(:,2))-1,max(X(:,2))+1,250));
gridX=[x1(:),x2(:)]; gridPred=naive_bayes_predict(model,gridX);
figure('Color','w'); gscatter(gridX(:,1),gridX(:,2),gridPred,[.92 .82 .82;.82 .88 .96],'.',1); hold on;
gscatter(Xtest(:,1),Xtest(:,2),ytest,[.75 .1 .15;.1 .3 .75],'ox',7,'on');
title('Gaussian Naive Bayes: held-out samples and decision regions');
xlabel('Feature 1'); ylabel('Feature 2'); grid on;

