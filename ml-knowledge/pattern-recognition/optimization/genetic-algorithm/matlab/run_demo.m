%RUN_DEMO Reproducible bounded quadratic maximization example.
clear; close all; clc;
rng(17,'twister');
objective=@(x) -sum((x-0.25).^2);
[bestX,bestF,history]=genetic_algorithm(objective,8,80,250,0.8,1/8,[zeros(1,8);ones(1,8)],3,2,true);
figure('Color','w');
plot(0:numel(history)-1,history,'LineWidth',1.8,'Color',[0.08 0.35 0.65]); hold on;
yline(0,'--','Known global optimum','Color',[0.7 0.2 0.2]);
grid on; xlabel('Generation'); ylabel('Best-so-far objective value');
title('Real-Coded Genetic Algorithm Convergence');
fprintf('Best candidate: %s\n',mat2str(bestX,5));
fprintf('Best objective value: %.8g\n',bestF);
outDir=fullfile(fileparts(mfilename('fullpath')),'..','assets');
if ~exist(outDir,'dir'), mkdir(outDir); end
exportgraphics(gcf,fullfile(outDir,'ga_convergence_matlab.png'),'Resolution',180);
