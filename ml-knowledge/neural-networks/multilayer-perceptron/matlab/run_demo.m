%RUN_DEMO Compare the from-scratch and built-in MLP regressors on held-out data.
clear; close all; clc;
rng(2026,'twister');
n=240; x=-10+20*rand(n,1); y=sin(x)+0.15*randn(n,1);
order=randperm(n); trainIdx=order(1:168); valIdx=order(169:204); testIdx=order(205:end);
X=x; Y=y;
rng(11,'twister');
options=struct('LearningRate',0.01,'Epochs',3500,'BatchSize',32,'L2',1e-4);
[scratch,history]=mlp_train(X(trainIdx,:),Y(trainIdx),20,options,X(valIdx,:),Y(valIdx));
library=mlp_library(X(trainIdx,:),Y(trainIdx),20,1e-4);
grid=linspace(-10,10,500)';
predScratch=mlp_predict(scratch,grid); predLibrary=predict(library,grid);
testScratch=mlp_predict(scratch,X(testIdx,:)); testLibrary=predict(library,X(testIdx,:));
mseScratch=mean((Y(testIdx)-testScratch).^2); mseLibrary=mean((Y(testIdx)-testLibrary).^2);

figure('Color','w','Position',[100 100 900 700]);
tiledlayout(2,1,'TileSpacing','compact');
nexttile; hold on;
scatter(x(trainIdx),y(trainIdx),18,[0.52 0.59 0.68],'filled','MarkerFaceAlpha',0.4,'DisplayName','Training observations');
scatter(x(testIdx),y(testIdx),28,[0.82 0.48 0.17],'filled','DisplayName','Held-out test observations');
plot(grid,sin(grid),'--','Color',[0.15 0.19 0.25],'LineWidth',1.5,'DisplayName','Underlying sin(x)');
plot(grid,predScratch,'Color',[0.08 0.35 0.65],'LineWidth',1.8,'DisplayName',sprintf('From scratch (test MSE %.3f)',mseScratch));
plot(grid,predLibrary,'Color',[0.72 0.23 0.20],'LineWidth',1.8,'DisplayName',sprintf('fitrnet (test MSE %.3f)',mseLibrary));
grid on; xlabel('x'); ylabel('y'); title('MLP Regression on Noisy Sine Data'); legend('Location','southoutside','NumColumns',2);
nexttile; plot(history.TrainMSE,'LineWidth',1.6,'DisplayName','Training MSE'); hold on;
plot(history.ValidationMSE,'LineWidth',1.6,'DisplayName','Validation MSE');
grid on; xlabel('Epoch'); ylabel('MSE (target scale)'); title('From-Scratch MLP Learning Curves'); legend('Location','best');
fprintf('Test MSE (from scratch): %.6f\n',mseScratch);
fprintf('Test MSE (fitrnet): %.6f\n',mseLibrary);
outDir=fullfile(fileparts(mfilename('fullpath')),'..','assets');
if ~exist(outDir,'dir'), mkdir(outDir); end
exportgraphics(gcf,fullfile(outDir,'mlp_regression_results_matlab.png'),'Resolution',180);
