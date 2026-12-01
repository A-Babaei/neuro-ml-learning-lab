%% HW2: corrected references and band-limited resampling
% Input: official BCI Competition IV Dataset 1, 100 Hz MAT release.
% cnt is [samples x channels], in integer counts (0.1 microvolt/count).
% Channel 24 is CFC8 according to nfo.clab; it is not a mastoid electrode.

clear; close all; clc;
dataFile = getenv('BCI_DATASET');
if isempty(dataFile), dataFile = 'BCICIV_calib_ds1d_100Hz.mat'; end
S = load(dataFile, 'cnt', 'nfo');
Xuv = 0.1 * double(S.cnt);                 % samples x channels, microvolts
fs = double(S.nfo.fs);
labels = cellstr(string(S.nfo.clab(:)));
assert(size(Xuv,2) == numel(labels), 'Channel count and labels do not match.');
assert(fs == 100, 'This example and rate choices expect the 100-Hz release.');

%% True common-average reference: subtract channel mean at EACH sample
CAR = Xuv - mean(Xuv, 2);

%% Name-verified single-channel reference (educational comparison only)
refName = 'CFC8';
refIdx = find(strcmpi(labels, refName), 1);
assert(~isempty(refIdx), 'Reference channel %s is absent.', refName);
CFC8ref = Xuv - Xuv(:, refIdx);
% For a linked mastoid reference, M1 and M2 must be acquired, verified
% channels. This dataset has no mastoid labels, so do not fabricate one.

%% Plot against real time, with labels and units
channelName = 'CCP1';
ch = find(strcmpi(labels, channelName), 1);
if isempty(ch), ch = 1; channelName = labels{ch}; end
nShow = min(size(Xuv,1), round(5*fs));
t = (0:nShow-1)' / fs;
fig = figure('Color','w','Name','Reference comparison');
plot(t, Xuv(1:nShow,ch), 'DisplayName','Original reference'); hold on;
plot(t, CAR(1:nShow,ch), 'DisplayName','True CAR');
plot(t, CFC8ref(1:nShow,ch), 'DisplayName','CFC8 reference (not mastoid)');
grid on; xlabel('Time (s)'); ylabel('Amplitude (muV)');
title(sprintf('Reference choices — %s', channelName)); legend('Location','best');
outDir = fullfile(fileparts(mfilename('fullpath')), '..', 'figures', 'generated');
if ~exist(outDir,'dir'), mkdir(outDir); end
exportgraphics(fig, fullfile(outDir,'reference_comparison.png'), 'Resolution',180);

%% Band-limit and resample only when an analysis justifies it
bands = [8 12; 13 30]; targetFs = [32 80]; names = {'Alpha (8–12 Hz)','Beta (13–30 Hz)'};
fig = figure('Color','w','Name','Band-limited resampling'); tiledlayout(2,1);
for k = 1:2
    lo = bands(k,1); hi = bands(k,2); fsNew = targetFs(k);
    assert(fsNew > 2*hi, 'Target rate must exceed twice the highest retained frequency.');
    [b,a] = butter(6, [lo hi]/(fs/2), 'bandpass');
    filtered = filtfilt(b,a,Xuv(:,ch));
    [p,q] = rat(fsNew/fs, 1e-12);
    y = resample(filtered,p,q);              % polyphase FIR anti-alias filter
    t0 = (0:numel(filtered)-1)'/fs;
    t1 = (0:numel(y)-1)'/fsNew;
    duration = min([3, t0(end), t1(end)]);
    nexttile;
    plot(t0(t0<=duration),filtered(t0<=duration),'DisplayName',sprintf('Filtered at %g Hz',fs)); hold on;
    plot(t1(t1<=duration),y(t1<=duration),'DisplayName',sprintf('Resampled at %g Hz',fsNew));
    grid on; xlabel('Time (s)'); ylabel('Amplitude (muV)'); title(names{k}); legend('Location','best');
end
exportgraphics(fig, fullfile(outDir,'band_limited_resampling.png'), 'Resolution',180);

fprintf('Loaded %d samples x %d channels at %.1f Hz. Channel 24 label: %s\n', ...
    size(Xuv,1), size(Xuv,2), fs, labels{24});
fprintf('Figures saved in %s\n', outDir);
