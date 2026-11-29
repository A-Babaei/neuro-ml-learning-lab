function model = linear_svm_from_scratch(X, y, C, learningRate, epochs, seed)
%LINEAR_SVM_FROM_SCRATCH Linear soft-margin SVM by batch subgradient descent.
% X is samples-by-features; y must contain exactly -1 and +1.
% Minimizes 0.5*||w||^2 + C*mean(max(0,1-y.*(X*w+b))).
if nargin < 3 || isempty(C), C = 1; end
if nargin < 4 || isempty(learningRate), learningRate = 0.01; end
if nargin < 5 || isempty(epochs), epochs = 2000; end
if nargin < 6 || isempty(seed), seed = 42; end
validateattributes(X, {'numeric'}, {'2d','real','finite','nonempty'});
y = y(:);
if size(X,1) ~= numel(y) || ~isequal(sort(unique(y)), [-1; 1])
    error('X must match y, and labels must be exactly -1 and +1.');
end
validateattributes(C, {'numeric'}, {'scalar','positive','finite'});
validateattributes(learningRate, {'numeric'}, {'scalar','positive','finite'});
validateattributes(epochs, {'numeric'}, {'scalar','integer','positive'});
rng(seed);
n = size(X,1); w = zeros(size(X,2),1); b = 0; objective = zeros(epochs,1);
for epoch = 1:epochs
    active = y .* (X*w+b) < 1;
    gradW = w - (C/n) * X(active,:)' * y(active);
    gradB = -(C/n) * sum(y(active));
    rate = learningRate / sqrt(1 + (epoch-1)/100);
    w = w - rate*gradW; b = b - rate*gradB;
    objective(epoch) = 0.5*(w'*w) + C*mean(max(0,1-y.*(X*w+b)));
end
model.coef = w; model.intercept = b; model.objective = objective;
end

