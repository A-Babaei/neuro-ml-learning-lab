function model = svr_library(X,y,kernel,C,epsilon,kernelScale,standardize)
%SVR_LIBRARY MATLAB fitrsvm wrapper. Requires Statistics and ML Toolbox.
% Rows of X are observations. MATLAB's Gaussian kernel is the RBF kernel.
if nargin<3 || isempty(kernel), kernel='gaussian'; end
if nargin<4 || isempty(C), C=1; end
if nargin<5 || isempty(epsilon), epsilon=0.1; end
if nargin<6 || isempty(kernelScale), kernelScale='auto'; end
if nargin<7 || isempty(standardize), standardize=true; end
y=y(:);
if isempty(X)||size(X,1)~=numel(y)||any(~isfinite(X(:)))||any(~isfinite(y))
    error('X and y must be finite, nonempty, with matching observations.');
end
model=fitrsvm(X,y,'KernelFunction',kernel,'BoxConstraint',C,...
    'Epsilon',epsilon,'KernelScale',kernelScale,'Standardize',logical(standardize));
end

