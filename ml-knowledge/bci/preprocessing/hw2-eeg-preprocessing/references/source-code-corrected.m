%% Corrected and annotated transcription of the supplied HW2 source listing
% Data: BCI Competition IV Dataset 1, subject a, 100 Hz release.
% Official units: 0.1 microvolt per integer count.
% IMPORTANT: Dataset channel 24 is CFC8, not a mastoid electrode.

S = load('BCICIV_calib_ds1d_100Hz.mat', 'cnt', 'nfo');
Xuv = 0.1 * double(S.cnt);                 % samples x channels, microvolts
fs = double(S.nfo.fs);
labels = cellstr(string(S.nfo.clab(:)));
t = (0:size(Xuv,1)-1)' / fs;               % seconds, not sample index

% True common average reference: one across-channel mean per time sample.
CAR = Xuv - mean(Xuv, 2);

% Reproduces the original channel-24 operation under its correct label.
idxCFC8 = find(strcmpi(labels,'CFC8'),1);
assert(~isempty(idxCFC8), 'CFC8 is not present in the supplied channel labels.');
CFC8ref = Xuv - Xuv(:,idxCFC8);

% For a physical linked-mastoid reference, both mastoid signals must be
% present as actual recorded channels. Dataset 1 does not provide them.

% Example plot for the channel named CCP1.
idx = find(strcmpi(labels,'CCP1'),1);
if isempty(idx), error('CCP1 was not found in nfo.clab.'); end
n = min(size(Xuv,1), round(5*fs));
figure('Color','w');
plot(t(1:n),Xuv(1:n,idx)); hold on;
plot(t(1:n),CAR(1:n,idx));
plot(t(1:n),CFC8ref(1:n,idx)); grid on;
xlabel('Time (s)'); ylabel('Amplitude (muV)');
legend('Original reference','True CAR','CFC8 reference (not mastoid)');
title(sprintf('Reference comparison: %s',labels{idx}));
