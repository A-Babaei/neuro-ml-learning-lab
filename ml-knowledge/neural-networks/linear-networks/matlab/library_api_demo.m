%% MATLAB toolbox APIs for linear classification and regression
% Requires Statistics and Machine Learning Toolbox. Scaling is included in
% each fitted estimator; for cross-validation, fit each model only per fold.
clear; clc; rng(12);
X=[randn(50,2)*.4-1;randn(50,2)*.4+1]; y=[-ones(50,1);ones(50,1)];
mdl=fitclinear(X,y,'Learner','logistic','Regularization','ridge','Lambda',1e-3,'Solver','lbfgs','Standardize',true);
pred=predict(mdl,X); fprintf('Logistic linear classifier training accuracy: %.1f%%\n',100*mean(pred==y));

x=linspace(-2,2,100)'; target=1.6*x-.4+.35*randn(size(x));
reg=fitrlinear(x,target,'Learner','leastsquares','Regularization','ridge','Lambda',1,'Solver','lbfgs','Standardize',true);
yhat=predict(reg,x); fprintf('Ridge regression training RMSE: %.4f\n',sqrt(mean((target-yhat).^2)));
% fitclinear logistic loss is not a perceptron/LMS library equivalent; use
% perceptron_fit.m and adaline_lms_fit.m for those specific update rules.
