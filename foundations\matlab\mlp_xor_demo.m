%% Small two-layer MLP for XOR using explicit backpropagation
clear; close all; clc;
rng(7); X=[0 0;0 1;1 0;1 1]; y=[0;1;1;0];
hidden=4; eta=.25; epochs=8000;
W1=.7*randn(2,hidden); b1=zeros(1,hidden); W2=.7*randn(hidden,1); b2=0;
loss=zeros(epochs,1);
for ep=1:epochs
    z1=X*W1+b1; a1=tanh(z1); z2=a1*W2+b2;
    p=1./(1+exp(-max(min(z2,40),-40)));
    loss(ep)=-mean(y.*log(p+1e-12)+(1-y).*log(1-p+1e-12));
    d2=(p-y)/size(X,1); gW2=a1'*d2; gb2=sum(d2,1);
    d1=(d2*W2').*(1-a1.^2); gW1=X'*d1; gb1=sum(d1,1);
    W2=W2-eta*gW2; b2=b2-eta*gb2; W1=W1-eta*gW1; b1=b1-eta*gb1;
end
fprintf('Predicted probabilities: '); disp(1./(1+exp(-(tanh(X*W1+b1)*W2+b2)))');

[gx,gy]=meshgrid(linspace(-.2,1.2,160)); gridX=[gx(:) gy(:)];
gz=1./(1+exp(-(tanh(gridX*W1+b1)*W2+b2))); gz=reshape(gz,size(gx));
subplot(1,2,1); semilogy(max(loss,1e-12),'LineWidth',1.2); grid on;
xlabel('Epoch'); ylabel('Binary cross-entropy'); title('XOR training loss');
subplot(1,2,2); contourf(gx,gy,gz,10,'LineColor','none'); hold on; contour(gx,gy,gz,[.5 .5],'k','LineWidth',1.3);
scatter(X(:,1),X(:,2),90,y,'filled','MarkerEdgeColor','w'); colorbar;
xlabel('x_1'); ylabel('x_2'); title('MLP decision regions for XOR'); axis equal tight;
