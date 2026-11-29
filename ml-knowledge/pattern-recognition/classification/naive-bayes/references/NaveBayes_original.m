clc;clear;close all
% A.Babaei      Date: 28/7/2024
% Nave-Beysian

%% parameter
mu1=[0
     0];
sigma1= [1 0.5;
        0.5 6];
mu2=[3
     3];
sigma2= [1 0.5;
         0.5 6];

data1= mvnrnd(mu1,sigma1,30)';
data2= mvnrnd(mu2,sigma2,30)';

figure('Name','Beysian');
plot(data1(1,:),data1(2,:),'.r','markersize',15,'linewidth',1.5)
hold on
plot(data2(1,:),data2(2,:),'.b','markersize',15,'linewidth',1.5)
title('Neve-Beysian Classifier','FontSize',20);
xlabel('x','FontSize',16); ylabel('y','FontSize',16);
set(gca,'FontSize',18); grid on;

%% classifiy test data using nave bayes
datatest=[data1,data2];

pw1= 1/2;
pw2= 1/2;

mup1= mean(data1,2);
mup2= mean(data2,2);

sigmap1= cov(data1');
sigmap2= cov(data2');


pw=[pw1,pw2];
muP= [mup1,mup2];
sigmaP(:,:,1) = sigmap1;
sigmaP(:,:,2) = sigmap2;

 
for i=1:size(datatest,2)
    xi= datatest(:,i);
    for j= 1:size(muP,2)
        L(j) =  mypdf(xi,muP(:,j),sigmaP(:,:,j));
        ps(j) = L(j) * pw(j);
    end
    [~,group(i)] = max(ps);
end

%%

ind1= find(group==1);
plot(datatest(1,ind1),datatest(2,ind1),'or','markersize',20,'linewidth',2)

ind2= find(group==2);
plot(datatest(1,ind2),datatest(2,ind2),'sb','markersize',20,'linewidth',2)

%% Power Density Function
function [f]= mypdf(xi,muj,sigmaj)
f= (1/sqrt( (2*pi)^length(xi) *det(sigmaj))) * ...
        exp( -0.5 * (xi-muj)'*inv(sigmaj)*(xi-muj));
end
















