function [w,b] = least_squares_fit(X,y,lambda,penalizeBias)
%LEAST_SQUARES_FIT Stable least squares or ridge using augmented least squares.
arguments
    X (:,:) double
    y (:,1) double
    lambda (1,1) double {mustBeNonnegative} = 0
    penalizeBias (1,1) logical = false
end
assert(size(X,1)==numel(y),'X rows must match targets.');
Xa=[X ones(size(X,1),1)];
if lambda==0
    beta=Xa\y;
else
    P=eye(size(Xa,2)); if ~penalizeBias, P(end,end)=0; end
    beta=[Xa;sqrt(lambda)*P]\[y;zeros(size(Xa,2),1)];
end
w=beta(1:end-1); b=beta(end);
end
