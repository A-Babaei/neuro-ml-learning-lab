%% Optional EEGLAB ICA preparation for HW3 (no automatic component removal)
% Fit ICA on an appropriate continuous copy or a carefully selected training
% dataset, inspect components, document manual decisions, and compare before/
% after using held-out trials. This example only fits and saves extended
% Infomax weights. It deliberately does not choose artifact components.
clear; clc;
dataFile=getenv('BCI_DATASET');
if isempty(dataFile), dataFile='BCICIV_calib_ds1b_100Hz.mat'; end
D=load(dataFile,'cnt','nfo');
fs=double(D.nfo.fs); Xuv=0.1*double(D.cnt)';
labels=cellstr(string(D.nfo.clab(:)));
EEG=pop_importdata('dataformat','array','data',Xuv,'srate',fs, ...
    'nbchan',size(Xuv,1),'setname','BCI_IV_Dataset1b_HW3');
for k=1:numel(labels), EEG.chanlocs(k).labels=labels{k}; end
EEG=eeg_checkset(EEG);
% Review bad channels and data rank first. If CAR was applied, expect rank <= C-1.
EEGfit=pop_eegfiltnew(EEG,'locutoff',1);
EEGica=pop_runica(EEGfit,'icatype','runica','extended',1,'interrupt','on');
outDir=fullfile(fileparts(mfilename('fullpath')),'..','ica-output');
if ~exist(outDir,'dir'), mkdir(outDir); end
pop_saveset(EEGica,'filename','hw3_extended_infomax.set','filepath',outDir);
% Use pop_selectcomps(EEGica, 1:EEGica.nbchan) and inspect maps, spectra,
% activations and external EOG/ECG channels before deciding any rejection.
fprintf('Weights saved. No ICA components were removed.\n');
