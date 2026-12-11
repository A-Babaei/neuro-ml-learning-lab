%% Perceptron learning on a linearly separable AND dataset
clear; close all; clc;
X=[0 0;0 1;1 0;1 1]; y=[-1;-1;-1;1];
eta=0.1; maxEpochs=100; Xa=[X ones(size(X,1),1)]; w=zeros(size(Xa,2),1);
converged=false;
for epoch=1:maxEpochs
    errors=0;
    for i=1:size(Xa,1)
        if y(i)*(w'*Xa(i,:)')<=0
            w=w+eta*y(i)*Xa(i,:)'; errors=errors+1;
        end
    end
    if errors==0, converged=true; break; end
end
prediction=sign(Xa*w); prediction(prediction==0)=1;
fprintf('epochs=%d, converged=%d, accuracy=%.1f%%\n',epoch,converged,100*mean(prediction==y));
scatter(X(y==-1,1),X(y==-1,2),90,[.14 .39 .80],'filled'); hold on;
scatter(X(y==1,1),X(y==1,2),90,[.75 .20 .17],'filled');
xx=linspace(-.3,1.3,100); if abs(w(2))>eps, plot(xx,-(w(1)*xx+w(3))/w(2),'k','LineWidth',1.5); end
xlim([-.3 1.3]); ylim([-.3 1.3]); grid on; xlabel('x_1'); ylabel('x_2');
title('Perceptron: linearly separable AND'); legend('Class -1','Class +1','Boundary','Location','best');
