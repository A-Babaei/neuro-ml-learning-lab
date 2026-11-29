function yhat=svr_predict(model,X)
%SVR_PREDICT Evaluate an epsilon-SVR model returned by svr_from_scratch.
dot=model.Xtrain*X';
switch lower(model.kernel)
    case 'linear'
        K=dot;
    case 'polynomial'
        K=(dot+1).^model.kernelparameter;
    case {'rbf','gaussian'}
        p=model.kernelparameter;
        d2=max(sum(model.Xtrain.^2,2)+sum(X.^2,2)'-2*dot,0);
        K=exp(-d2/(2*p^2));
    otherwise
        error('kernel must be linear, polynomial, or rbf');
end
yhat=model.dualcoef'*K+model.intercept;
end

