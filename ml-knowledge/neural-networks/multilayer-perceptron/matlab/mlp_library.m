function model = mlp_library(Xtrain,Ytrain,hiddenSizes,lambda)
%MLP_LIBRARY Built-in MATLAB MLP regression via fitrnet (Stats and ML Toolbox).
% For up-to-date simple regression workflows, fitrnet is preferred over legacy fitnet.
if nargin<3 || isempty(hiddenSizes), hiddenSizes=20; end
if nargin<4 || isempty(lambda), lambda=1e-4; end
model=fitrnet(Xtrain,Ytrain,'LayerSizes',hiddenSizes, ...
    'Activations','tanh','Standardize',true,'Lambda',lambda);
end
