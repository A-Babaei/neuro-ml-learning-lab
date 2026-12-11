function [w,b,loss] = adaline_lms_fit(X,y,eta,epochs)
%ADALINE_LMS_FIT Online LMS/Adaline with squared error; observations are rows.
arguments
    X (:,:) double
    y (:,1) double
    eta (1,1) double {mustBePositive} = 0.01
    epochs (1,1) double {mustBeInteger,mustBePositive} = 100
end
assert(size(X,1)==numel(y),'X rows must match targets.');
w=zeros(size(X,2),1); b=0; loss=zeros(epochs,1);
for ep=1:epochs
    for i=1:size(X,1)
        err=y(i)-(X(i,:)*w+b);
        w=w+eta*err*X(i,:)'; b=b+eta*err;
    end
    residual=X*w+b-y; loss(ep)=0.5*mean(residual.^2);
end
end
