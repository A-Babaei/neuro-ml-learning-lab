%RUN_DEMO Reproduce representative Izhikevich model firing patterns.
clear; close all; clc;
dt = 0.25; duration = 200; t = (0:dt:duration-dt)';
cases = {
    'Tonic spiking', struct('a',.02,'b',.2,'c',-65,'d',6), 14*ones(size(t)), -65;
    'Chattering', struct('a',.02,'b',.2,'c',-50,'d',2), 15*ones(size(t)), -65;
    'Resonator: damped response', struct('a',.1,'b',.26,'c',-65,'d',2), ...
        0.5*double(t>=10 & t<11), -62.5};
figure('Color','w','Position',[100 100 1100 800]);
for k = 1:size(cases,1)
    r = izhikevich_simulate(cases{k,2},cases{k,3},duration,dt,cases{k,4});
    subplot(3,1,k); plot(r.time_ms,r.voltage_mv,'LineWidth',1.25,'Color',[.09 .39 .68]);
    grid on; ylabel('Membrane potential (mV)');
    title(sprintf('%s | %d spikes',cases{k,1},numel(r.spike_times_ms)));
end
xlabel('Time (ms)');
sgtitle('Izhikevich neuron: representative firing dynamics');
outDir = fullfile(fileparts(mfilename('fullpath')),'figures');
if ~exist(outDir,'dir'), mkdir(outDir); end
exportgraphics(gcf,fullfile(outDir,'izhikevich_firing_patterns_matlab.png'),'Resolution',180);
