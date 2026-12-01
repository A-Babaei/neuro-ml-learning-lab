function run_demo(dataFile, outputDir)
%RUN_DEMO Plot the supplied BCI Competition IV Dataset 1a calibration data.
% Example: run_demo("BCICIV_calib_ds1a_100Hz.mat")
if nargin < 1 || strlength(string(dataFile)) == 0
    error('Pass the path to BCICIV_calib_ds1a_100Hz.mat as the first argument.');
end
if nargin < 2 || strlength(string(outputDir)) == 0
    outputDir = fullfile(fileparts(mfilename('fullpath')),'..','figures');
end
S = load(dataFile,'cnt','nfo');
fs = double(S.nfo.fs);
labels = string(S.nfo.clab(:));
data_uv = 0.1 * double(S.cnt); % official Dataset 1 count scale: 0.1 microvolt/count
result = bci_preprocessing(data_uv,fs,labels);
idx = find(labels == "T8",1); % channel 33 in the supplied report, confirmed by nfo.clab
if isempty(idx), error('T8 channel label was not present in the dataset metadata.'); end
x = data_uv(:,idx); y = result.bandpass_0p5_45_uv(:,idx);
nShow = min(numel(x),floor(20*fs)); t = (0:nShow-1)'/fs;
if ~exist(outputDir,'dir'), mkdir(outputDir); end

fig = figure('Color','w','Position',[80 80 1200 700]);
subplot(2,1,1); plot(t,x(1:nShow),'Color',[.55 .58 .62]); hold on;
plot(t,y(1:nShow),'Color',[.08 .40 .66]); grid on;
title(sprintf('Dataset 1a — T8, first %.0f s (counts converted to microvolts)',t(end)));
xlabel('Time (s)'); ylabel('Amplitude (µV)'); legend('Unfiltered','0.5–45 Hz','Location','best');
subplot(2,1,2);
[px,fx] = pwelch(x,[],[],[],fs); [py,fy] = pwelch(y,[],[],[],fs);
semilogy(fx,px,'Color',[.55 .58 .62]); hold on; semilogy(fy,py,'Color',[.08 .40 .66]);
xlim([0 fs/2]); grid on; title('Welch power spectral density');
xlabel('Frequency (Hz)'); ylabel('PSD (µV^2/Hz)'); legend('Unfiltered','0.5–45 Hz');
names = fieldnames(result.bands_uv);
exportgraphics(fig,fullfile(outputDir,'eeg_preprocessing_ds1a.png'),'Resolution',180);

figBands = figure('Color','w','Position',[100 50 1200 1000]);
for k=1:numel(names)
    subplot(numel(names),1,k);
    bandSignal = result.bands_uv.(names{k});
    plot(t,bandSignal(1:nShow,idx),'LineWidth',.8,'Color',[.08 .40 .66]);
    grid on; ylabel('µV'); title(strrep(names{k},'_',' '),'Interpreter','none');
end
xlabel('Time (s)'); sgtitle('Band-limited EEG components — T8');
exportgraphics(figBands,fullfile(outputDir,'eeg_frequency_bands_ds1a.png'),'Resolution',180);

deltaFull = result.bands_uv.delta(:,idx);
deltaDown = result.delta_9hz_uv(:,idx);
tDown = (0:numel(deltaDown)-1)'/9;
figDelta = figure('Color','w','Position',[100 100 1200 450]);
plot(t,deltaFull(1:nShow),'Color',[.72 .75 .78]); hold on;
stem(tDown(tDown<=t(end)),deltaDown(tDown<=t(end)),'Marker','none', ...
    'Color',[.10 .42 .68],'LineWidth',.8);
grid on; title('Delta band after low-pass band limitation and resampling to 9 Hz');
xlabel('Time (s)'); ylabel('Amplitude (µV)'); legend('0.5–4 Hz at 100 Hz','Resampled 0.5–4 Hz at 9 Hz');
exportgraphics(figDelta,fullfile(outputDir,'delta_downsampled_ds1a.png'),'Resolution',180);

fig2 = figure('Color','w','Position',[100 100 1200 450]);
plot(t,result.laplacian_uv(1:nShow),'Color',[.55 .58 .62]); hold on;
plot(t,result.laplacian_filtered_uv(1:nShow),'Color',[.69 .24 .44]); grid on;
title('Local spatial contrast around Cz (C1, C2, FCz, CPz)');
xlabel('Time (s)'); ylabel('Amplitude (µV)'); legend('Cz − mean(neighbors)','After 0.5–40 Hz filter');
exportgraphics(fig2,fullfile(outputDir,'cz_small_laplacian_ds1a.png'),'Resolution',180);
fprintf('Loaded %d samples × %d channels at %.3g Hz. Figures: %s\n', ...
    size(data_uv,1),size(data_uv,2),fs,outputDir);
end
