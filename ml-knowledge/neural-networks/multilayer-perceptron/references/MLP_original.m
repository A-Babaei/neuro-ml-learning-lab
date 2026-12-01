clc; clear; close all;
% A.Babaei    Date:28/8/2024

%% Multiple Linear Percentron (MLP-NN)
% parameters
% x=-4:0.4:4;
% x=-4:0.1:4;
x=-10:0.1:10;
% y=2*x+2;
% y=(exp(-x.^2));
y=sin(x);
% y=y+rand(size(y))*0.1;
y=y+rand(size(y))*0.3;

%
 ind= randperm(numel(y));
 x=x(ind);
 y= y(ind);

data= [x];
output= [y];

% plot the result
plot(x,y,'ko','linewidth',1,'markersize',8,'markerfacecolor',[1,0,0.5]);
title('Data','Output','FontSize',20);
set(gca,'FontSize',18); grid on;

%% training
% add bias to dataset
data= [-ones(1,size(data,2));data];

% define your nn structure
p= size(data,1);
nhid=20;
nout= 1;
etha=0.001;

% initialize synoptic weights & determine learning rate
wh= randn(nhid,p);
wo= rand(nout,nhid+1);
epoch=500;
for n= 1:epoch
    for i=1:size(data,2)
        xi= data(:,i);
        di= output(i);
   % forward propagation
        v1= wh*xi;
        y1= tanh(v1);
        y1= [-1;y1];
        
        v2= wo*y1;
        y2= (v2);
  % backward propagation
        e(i)= di-y2;
        delta_out= e(i) * (1);
        wo= wo + etha* delta_out*y1';

        delta_hid= (1-y1.^2) .* (delta_out*wo)';
        wh= wh + (etha* delta_hid(2:end)*xi');
    end
    MSE(n)= mse(e);
    disp(['MSE( ',num2str(n),' ): ',num2str(MSE(n))])
end
figure ('name','MSE of MLP Train');
plot(MSE,'linewidth',2);
title('MLP Error','FontSize',20);
set(gca,'FontSize',18); grid on;

%% test
for i=1:size(data,2)
    xi= data(:,i);
    % forward propagation
    v1= wh*xi;
    y1= tanh(v1);
    y1= [-1;y1];
    
    v2= wo*y1;
    y2= (v2);
    Yp(i)= (y2);
end

%% Plot
figure('name','MLP')

plot(y,'b','linewidth',2); hold on;
plot(Yp,'r','linewidth',2)
title('MLP','FontSize',20);
xlabel('x','FontSize',18); ylabel('y','FontSize',18);
legend('true','predicted');
set(gca,'FontSize',18); grid on;

subplot(3,1,3);
plot(y,'b','linewidth',2); hold on
plot(Yp,'r','linewidth',2)
title('MLP Output with 10 Hide Neuron','FontSize',20);
xlabel('x','FontSize',18); ylabel('y','FontSize',18);
legend('true','predicted');
set(gca,'FontSize',18); grid on;
    
subplot(3,1,2);
plot(MSE,'linewidth',2);
title('MLP Error','FontSize',20);
xlabel('Epoch','FontSize',18); ylabel('MSE','FontSize',18);
set(gca,'FontSize',18); grid on;

subplot(3,1,1);
plot(x,y,'ko','linewidth',1,'markersize',8,'markerfacecolor',[1,0,0.5]);
title('Data','Output','FontSize',20);
xlabel('x','FontSize',18); ylabel('y','FontSize',18);
set(gca,'FontSize',18); grid on;