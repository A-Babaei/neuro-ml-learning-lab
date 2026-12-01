%RUN_DEMO Classical Hodgkin-Huxley trace and fixed-step RK4 comparison.
clear; close all; clc;
p=hh_parameters();
pulse=struct('Start',10,'End',20,'Amplitude',10); % ms, ms, uA/cm^2
adaptive=hh_simulate(50,0.01,pulse,'ode15s',p);
fixed=hh_simulate(50,0.01,pulse,'rk4',p);
t=adaptive.time; Y=adaptive.state;
maxDifference=max(abs(Y(:,1)-fixed.state(:,1)));
fprintf('Peak membrane voltage: %.3f mV\n',max(Y(:,1)));
fprintf('Max |ode15s - RK4| voltage difference: %.3g mV\n',maxDifference);

figure('Color','w','Position',[100 100 900 760]);
tiledlayout(3,1,'TileSpacing','compact');
nexttile;
yyaxis left; plot(t,Y(:,1),'LineWidth',1.8,'Color',[0.08 0.35 0.65]);
ylabel('Voltage (mV)');
yyaxis right; area(t,adaptive.stimulus,'FaceColor',[0.87 0.54 0.21], ...
    'FaceAlpha',0.20,'EdgeColor','none'); ylabel('Current density (\muA/cm^2)');
title('Classical Hodgkin-Huxley Action Potential'); grid on;
nexttile;
plot(t,adaptive.INa,'LineWidth',1.4,'Color',[0.78 0.26 0.24]); hold on;
plot(t,adaptive.IK,'LineWidth',1.4,'Color',[0.20 0.52 0.36]);
plot(t,adaptive.IL,'LineWidth',1.4,'Color',[0.46 0.34 0.65]); yline(0,'k-','LineWidth',0.6);
ylabel('Current density (\muA/cm^2)'); title('Outward-Positive Ionic Currents');
legend('I_{Na}','I_K','I_L','Location','best','NumColumns',3); grid on;
nexttile;
plot(t,Y(:,2),'LineWidth',1.4,'Color',[0.78 0.26 0.24]); hold on;
plot(t,Y(:,3),'LineWidth',1.4,'Color',[0.46 0.34 0.65]);
plot(t,Y(:,4),'LineWidth',1.4,'Color',[0.20 0.52 0.36]);
xlabel('Time (ms)'); ylabel('Gate value'); ylim([-0.03 1.03]);
title('Voltage-Dependent Gating Variables');
legend('m (Na activation)','h (Na inactivation)','n (K activation)', ...
    'Location','best','NumColumns',3); grid on;
outDir=fullfile(fileparts(mfilename('fullpath')),'..','assets');
if ~exist(outDir,'dir'), mkdir(outDir); end
exportgraphics(gcf,fullfile(outDir,'hh_action_potential_matlab.png'),'Resolution',180);
