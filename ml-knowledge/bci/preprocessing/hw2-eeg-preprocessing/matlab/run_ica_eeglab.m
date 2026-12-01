%% Optional EEGLAB ICA algorithm comparison (fit only; no automatic rejection)
% Requires EEGLAB on the MATLAB path. The file is intentionally separate
% because ICA algorithm availability depends on EEGLAB and installed plugins.
% Use a working copy of the continuous EEG and choose rank after inspection.

clear; close all; clc;
dataFile = getenv('BCI_DATASET');
if isempty(dataFile), dataFile = 'BCICIV_calib_ds1d_100Hz.mat'; end
S = load(dataFile, 'cnt', 'nfo');
Xuv = 0.1 * double(S.cnt);                  % samples x channels, microvolts
fs = double(S.nfo.fs);
labels = cellstr(string(S.nfo.clab(:)));
EEG = pop_importdata('dataformat','array','data',Xuv', ...
    'srate',fs,'nbchan',size(Xuv,2),'setname','BCI_IV_Dataset1_HW2');
EEG = eeg_checkset(EEG);
for k = 1:numel(labels), EEG.chanlocs(k).labels = labels{k}; end
EEG = eeg_checkset(EEG);

% To compare on an ICA-conditioning copy, choose an explicit high-pass and
% preserve the unfiltered EEG separately for subsequent signal analysis.
EEGfit = pop_eegfiltnew(EEG, 'locutoff', 1);
% CAR reduces rank by one. Estimate and document rank before selecting the
% component count. The example uses one fewer than channel count for CAR data.
nComp = EEG.nbchan - 1;

outDir = fullfile(fileparts(mfilename('fullpath')), '..', 'ica-output');
if ~exist(outDir,'dir'), mkdir(outDir); end

% Extended Infomax (EEGLAB runica)
EEGinfomax = pop_runica(EEGfit, 'icatype','runica', ...
    'extended',1, 'pca',nComp, 'interrupt','on');
pop_saveset(EEGinfomax,'filename','extended_infomax.set','filepath',outDir);

% SOBI and acsobiro are available only when supported by the installed
% EEGLAB distribution/plugins. Exact syntax/options can vary by version.
% Verify options with help pop_runica and inspect EEG.etc before running.
% Example (uncomment only after confirming local function support):
% EEGsobi = pop_runica(EEGfit,'icatype','sobi','pca',nComp,'interrupt','on');
% EEGacsobiro = pop_runica(EEGfit,'icatype','acsobiro','pca',nComp,'interrupt','on');

% No components are removed in this script. Review maps, activations,
% spectra and auxiliary-channel correlations, then record manual decisions.
fprintf('Saved extended Infomax weights. No component rejection was performed.\n');
