%RUN_MUSIC_DEMO Reproducible six-element ULA MUSIC direction-finding demo.
clear; close all; clc;
rng(7);
M = 6;
N = 1000;
trueAngles = [-30, 10, 50];
scanAngles = -90:0.1:90;
dOverLambda = 0.5;
snrDb = 15;
n = (0:M-1).';
A = exp(-1i*2*pi*dOverLambda*n*sind(trueAngles));
sources = (randn(numel(trueAngles),N) + 1i*randn(numel(trueAngles),N))/sqrt(2);
signal = A*sources;
noisePower = mean(abs(signal(:)).^2)*10^(-snrDb/10);
noise = sqrt(noisePower/2)*(randn(M,N)+1i*randn(M,N));
X = signal + noise;
[spectrumDb, angles, eigenvalues] = music_spectrum(X,numel(trueAngles),scanAngles,dOverLambda);
figure('Color','w');
plot(angles,spectrumDb,'LineWidth',1.8); hold on;
for k = 1:numel(trueAngles)
    xline(trueAngles(k),'--','Color',[0.75 0.2 0.2]);
end
grid on; xlim([min(scanAngles),max(scanAngles)]); ylim([-50 2]);
xlabel('Direction of arrival (degrees)'); ylabel('Normalized MUSIC pseudospectrum (dB)');
title('MUSIC DOA Estimation — Six-Element ULA');
legend('MUSIC spectrum','True source DOA','Location','south');
fprintf('True DOAs (degrees): %s\n', mat2str(trueAngles));
fprintf('Covariance eigenvalues (descending): %s\n', mat2str(eigenvalues.',4));
outDir = fullfile(fileparts(mfilename('fullpath')),'..','assets');
if ~exist(outDir,'dir'), mkdir(outDir); end
exportgraphics(gcf,fullfile(outDir,'music_spectrum_matlab.png'),'Resolution',180);
