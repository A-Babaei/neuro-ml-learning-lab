function [model,history] = mlp_train(X,Y,hiddenSizes,options,Xval,Yval)
%MLP_TRAIN From-scratch dense MLP regressor trained with mini-batch Adam.
% Samples are rows. Hidden layers use tanh and the output layer is linear.
% The function standardizes predictors and targets using training data only.
if nargin<3 || isempty(hiddenSizes), hiddenSizes=20; end
if nargin<4 || isempty(options), options=struct(); end
if nargin<5, Xval=[]; end
if nargin<6, Yval=[]; end
options=withDefault(options,'LearningRate',0.01);
options=withDefault(options,'Epochs',1500);
options=withDefault(options,'BatchSize',32);
options=withDefault(options,'L2',1e-4);
options=withDefault(options,'Beta1',0.9);
options=withDefault(options,'Beta2',0.999);
options=withDefault(options,'Epsilon',1e-8);
validateattributes(X,{'numeric'},{'2d','real','finite','nonempty'});
validateattributes(Y,{'numeric'},{'2d','real','finite','nonempty'});
if isvector(Y), Y=Y(:); end
if size(X,1)~=size(Y,1) || size(X,1)<2, error('X and Y must have matching sample rows.'); end
if isempty(hiddenSizes) || any(hiddenSizes<1) || any(hiddenSizes~=floor(hiddenSizes))
    error('hiddenSizes must contain positive integers.');
end
validateattributes(options.LearningRate,{'numeric'},{'scalar','positive','finite'});
validateattributes(options.Epochs,{'numeric'},{'scalar','integer','positive'});
validateattributes(options.BatchSize,{'numeric'},{'scalar','integer','positive'});
validateattributes(options.L2,{'numeric'},{'scalar','nonnegative','finite'});
if xor(isempty(Xval),isempty(Yval)), error('Provide both Xval and Yval or neither.'); end

model.XMean=mean(X,1); model.XScale=std(X,0,1); model.XScale(model.XScale==0)=1;
model.YMean=mean(Y,1); model.YScale=std(Y,0,1); model.YScale(model.YScale==0)=1;
Xs=(X-model.XMean)./model.XScale; Ys=(Y-model.YMean)./model.YScale;
if ~isempty(Xval)
    if size(Xval,2)~=size(X,2) || size(Yval,1)~=size(Xval,1) || size(Yval,2)~=size(Y,2)
        error('Validation data dimensions must match training predictors and responses.');
    end
    Xvs=(Xval-model.XMean)./model.XScale;
end

layerSizes=[size(X,2),reshape(hiddenSizes,1,[]),size(Y,2)]; L=numel(layerSizes)-1;
W=cell(1,L); b=cell(1,L); mW=cell(1,L); vW=cell(1,L); mb=cell(1,L); vb=cell(1,L);
for layer=1:L
    fanIn=layerSizes(layer); fanOut=layerSizes(layer+1);
    limit=sqrt(6/(fanIn+fanOut));
    W{layer}=(2*rand(fanOut,fanIn)-1)*limit; b{layer}=zeros(fanOut,1);
    mW{layer}=zeros(size(W{layer})); vW{layer}=zeros(size(W{layer}));
    mb{layer}=zeros(size(b{layer})); vb{layer}=zeros(size(b{layer}));
end
history.TrainMSE=zeros(options.Epochs,1);
history.ValidationMSE=nan(options.Epochs,1);
step=0;
for epoch=1:options.Epochs
    order=randperm(size(Xs,1));
    for first=1:options.BatchSize:numel(order)
        idx=order(first:min(first+options.BatchSize-1,numel(order)));
        [A,pred]=forwardPass(W,b,Xs(idx,:)');
        delta=2*(pred-Ys(idx,:)')/numel(Ys(idx,:));
        dW=cell(1,L); db=cell(1,L);
        for layer=L:-1:1
            dW{layer}=delta*A{layer}' + options.L2*W{layer};
            db{layer}=sum(delta,2);
            if layer>1, delta=(W{layer}'*delta).*(1-A{layer}.^2); end
        end
        step=step+1;
        for layer=1:L
            mW{layer}=options.Beta1*mW{layer}+(1-options.Beta1)*dW{layer};
            vW{layer}=options.Beta2*vW{layer}+(1-options.Beta2)*(dW{layer}.^2);
            mb{layer}=options.Beta1*mb{layer}+(1-options.Beta1)*db{layer};
            vb{layer}=options.Beta2*vb{layer}+(1-options.Beta2)*(db{layer}.^2);
            mwHat=mW{layer}/(1-options.Beta1^step); vwHat=vW{layer}/(1-options.Beta2^step);
            mbHat=mb{layer}/(1-options.Beta1^step); vbHat=vb{layer}/(1-options.Beta2^step);
            W{layer}=W{layer}-options.LearningRate*mwHat./(sqrt(vwHat)+options.Epsilon);
            b{layer}=b{layer}-options.LearningRate*mbHat./(sqrt(vbHat)+options.Epsilon);
        end
    end
    [~,predNorm]=forwardPass(W,b,Xs'); pred=predNorm'.*model.YScale+model.YMean;
    history.TrainMSE(epoch)=mean((pred-Y).^2,'all');
    if ~isempty(Xval)
        [~,pv]=forwardPass(W,b,Xvs'); pv=pv'.*model.YScale+model.YMean;
        history.ValidationMSE(epoch)=mean((pv-Yval).^2,'all');
    end
end
model.Weights=W; model.Biases=b; model.HiddenSizes=hiddenSizes;
model.Options=options;
end

function options=withDefault(options,name,value)
if ~isfield(options,name) || isempty(options.(name)), options.(name)=value; end
end

function [A,out]=forwardPass(W,b,X)
A=cell(1,numel(W)+1); A{1}=X;
for layer=1:numel(W)-1, A{layer+1}=tanh(W{layer}*A{layer}+b{layer}); end
out=W{end}*A{end}+b{end};
end
