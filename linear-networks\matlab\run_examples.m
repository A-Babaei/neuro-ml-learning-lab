%% Demonstrate perceptron, Adaline/LMS, least squares and ridge
clear; close all; clc; rng(12);
outDir=fullfile(fileparts(mfilename('fullpath')),'..','figures');
if ~exist(outDir,'dir'), mkdir(outDir); end

%% Separable 2-D classification
X0=randn(50,2)*.45+[-1 -.8]; X1=randn(50,2)*.45+[1 .8];
X=[X0;X1]; y=[-ones(50,1);ones(50,1)];
[w,b,mistakes,converged]=perceptron_fit(X,y,.1,100);
fprintf('Perceptron converged=%d after %d epochs.\n',converged,numel(mistakes));
figure('Color','w'); subplot(1,2,1);
scatter(X0(:,1),X0(:,2),30,[.14 .39 .80],'filled'); hold on;
scatter(X1(:,1),X1(:,2),30,[.75 .20 .17],'filled');
xx=linspace(min(X(:,1))-.3,max(X(:,1))+.3,100);
if abs(w(2))>eps, plot(xx,-(w(1)*xx+b)/w(2),'k','LineWidth',1.5); end
grid on; xlabel('x_1'); ylabel('x_2'); title('Perceptron on separable data');
subplot(1,2,2); stem(1:numel(mistakes),mistakes,'filled'); grid on;
xlabel('Epoch'); ylabel('Mistake updates'); title('Perceptron learning');
exportgraphics(gcf,fullfile(outDir,'perceptron_separable_matlab.png'),'Resolution',180);

%% Noisy 1-D regression
rng(9); xr=linspace(-2,2,100)'; yr=1.6*xr-.4+.35*randn(size(xr));
[wm,bm,lmsLoss]=adaline_lms_fit(xr,yr,.02,120);
[wl,bl]=least_squares_fit(xr,yr,0); [wr,br]=least_squares_fit(xr,yr,8);
figure('Color','w'); subplot(1,2,1); scatter(xr,yr,20,'filled','MarkerFaceAlpha',.5); hold on;
plot(xr,xr*wm+bm,'LineWidth',1.2); plot(xr,xr*wl+bl,'LineWidth',1.2); plot(xr,xr*wr+br,'LineWidth',1.2);
grid on; xlabel('x'); ylabel('y'); title('LMS, least squares, ridge'); legend('Data','LMS','LS','Ridge','Location','best');
subplot(1,2,2); semilogy(max(lmsLoss,1e-12),'LineWidth',1.2); grid on;
xlabel('Epoch'); ylabel('Half mean squared error'); title('LMS objective');
exportgraphics(gcf,fullfile(outDir,'lms_least_squares_matlab.png'),'Resolution',180);
