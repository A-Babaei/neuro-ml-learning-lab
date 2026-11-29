%A.Babaei   Date: 2024/9/29    Time:23:32
% SVR Predictor
%%
function [output] = SVRpredict(mdl,Xtest)
Xtrain= mdl.Xtrain;
kernel=mdl.kernel;
kernelPar= mdl.kernelparameter;
bo= mdl.bo;
alphan= mdl.alphan;
[ker] = kernelfunction(Xtrain,Xtest,kernel,kernelPar);
output= (alphan'*ker)+bo;
end

%% kernel: linear, rbf,polynomial
function [ker] = kernelfunction(Xi,Xj,kernel,par)
switch kernel
    case ('linear')
        ker= Xi'*Xj;
    case ('polynomial')
        d= par;
        ker= (Xi'*Xj + 1).^d;
    case('rbf')
        sigma= par;
        for i=1:size(Xi,2)
            xi= Xi(:,i);
            for j=1:size(Xj,2)
                xj= Xj(:,j);
                ker(i,j)= exp((-0.5/sigma^2)*norm(xi-xj)^2);
            end
        end
    otherwise
        error('not defined correct kernel(linear, rbf,polynomial)')
end
end
