function Yhat = mlp_predict(model,X)
%MLP_PREDICT Predict with a model returned by mlp_train.
validateattributes(X,{'numeric'},{'2d','real','finite'});
if size(X,2)~=numel(model.XMean), error('X must have the fitted number of feature columns.'); end
X=(X-model.XMean)./model.XScale;
A=X';
for layer=1:numel(model.Weights)-1, A=tanh(model.Weights{layer}*A+model.Biases{layer}); end
Ynorm=(model.Weights{end}*A+model.Biases{end})';
Yhat=Ynorm.*model.YScale+model.YMean;
end
