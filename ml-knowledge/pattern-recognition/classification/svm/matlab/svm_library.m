function model = svm_library(X, y, kernel, C, kernelScale, standardize)
%SVM_LIBRARY MATLAB fitcsvm wrapper. Requires Statistics and ML Toolbox.
% X has observations in rows. For RBF, kernelScale is MATLAB's scale value.
if nargin < 3 || isempty(kernel), kernel = 'rbf'; end
if nargin < 4 || isempty(C), C = 1; end
if nargin < 5 || isempty(kernelScale), kernelScale = 'auto'; end
if nargin < 6 || isempty(standardize), standardize = true; end
if size(X,1) ~= numel(y) || isempty(X) || any(~isfinite(X(:)))
    error('X must be finite, nonempty, and have one row per label.');
end
if numel(unique(y)) < 2, error('At least two classes are required.'); end
args = {'KernelFunction', kernel, 'BoxConstraint', C, ...
    'Standardize', logical(standardize), 'ClassNames', unique(y)};
if strcmpi(kernel,'rbf'), args = [args, {'KernelScale', kernelScale}]; end
model = fitcsvm(X, y, args{:});
end

