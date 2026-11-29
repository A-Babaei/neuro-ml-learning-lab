function model = svr_from_scratch(X,y,kernel,par,C,epsilon,tolerance)
%SVR_FROM_SCRATCH Epsilon-SVR dual with explicit QP formulation and kernel.
% Requires Optimization Toolbox quadprog. X has observations in rows.
if nargin<3||isempty(kernel), kernel='rbf'; end
if nargin<4||isempty(par), par=1; end
if nargin<5||isempty(C), C=1; end
if nargin<6||isempty(epsilon), epsilon=0.1; end
if nargin<7||isempty(tolerance), tolerance=1e-7; end
y=y(:); n=size(X,1);
if n==0||numel(y)~=n||any(~isfinite(X(:)))||any(~isfinite(y))
    error('X and y must be finite, nonempty, with matching rows.');
end
if C<=0||epsilon<0, error('C must be positive and epsilon nonnegative.'); end
K=kernel_matrix(X,X,kernel,par); H=[K,-K;-K,K]; H=(H+H')/2;
f=[epsilon-y;epsilon+y]; Aeq=[ones(1,n),-ones(1,n)];
lb=zeros(2*n,1); ub=C*ones(2*n,1);
options=optimoptions('quadprog','Display','off','OptimalityTolerance',tolerance);
[beta,~,exitflag,~,lambda]=quadprog(H,f,[],[],Aeq,0,lb,ub,[],options);
if exitflag<=0, error('quadprog failed to converge; exit flag %d.',exitflag); end
coef=beta(1:n)-beta(n+1:end); raw=K*coef;
freePositive=beta(1:n)>tolerance & beta(1:n)<C-tolerance;
freeNegative=beta(n+1:end)>tolerance & beta(n+1:end)<C-tolerance;
biasCandidates=[y(freePositive)-epsilon-raw(freePositive); ...
    y(freeNegative)+epsilon-raw(freeNegative)];
if ~isempty(biasCandidates), bias=mean(biasCandidates); else, bias=median(y-raw); end
model.Xtrain=X; model.dualcoef=coef; model.intercept=bias;
model.kernel=kernel; model.kernelparameter=par; model.supportindices=find(abs(coef)>tolerance);
model.exitflag=exitflag; model.equalityMultiplier=lambda.eqlin;
end

function K=kernel_matrix(A,B,kind,p)
dot=A*B';
switch lower(kind)
    case 'linear'
        K=dot;
    case 'polynomial'
        K=(dot+1).^p;
    case {'rbf','gaussian'}
        d2=max(sum(A.^2,2)+sum(B.^2,2)'-2*dot,0);
        K=exp(-d2/(2*p^2));
    otherwise
        error('kernel must be linear, polynomial, or rbf');
end
end

