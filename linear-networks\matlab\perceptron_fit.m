function [w,b,mistakes,converged] = perceptron_fit(X,y,eta,maxEpochs)
%PERCEPTRON_FIT Online perceptron for labels -1/+1; observations are rows.
arguments
    X (:,:) double
    y (:,1) double
    eta (1,1) double {mustBePositive} = 0.1
    maxEpochs (1,1) double {mustBeInteger,mustBePositive} = 100
end
assert(size(X,1)==numel(y),'X rows must match labels.');
assert(all(ismember(unique(y),[-1 1])),'Labels must be -1/+1.');
w=zeros(size(X,2),1); b=0; mistakes=zeros(maxEpochs,1); converged=false;
for ep=1:maxEpochs
    for i=1:size(X,1)
        if y(i)*(w'*X(i,:)'+b)<=0
            w=w+eta*y(i)*X(i,:)'; b=b+eta*y(i); mistakes(ep)=mistakes(ep)+1;
        end
    end
    if mistakes(ep)==0, converged=true; mistakes=mistakes(1:ep); return; end
end
end
