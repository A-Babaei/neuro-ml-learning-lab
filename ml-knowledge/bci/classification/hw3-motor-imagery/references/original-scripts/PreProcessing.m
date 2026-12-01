clc; clear; close all;
% Author: A.Babaei 
% Date: 2/1/2025
% BCI Exercise 3
% Project: EEG Signal PreProcessing 
% Purpose: EEG Signal Preprocessing, Feature Extraction, and Visualization

%% Load dataset
load('BCICIV_calib_ds1ی_100Hz.mat')
signal = double(cnt);  % EEG data (samples x channels)
frequnce = nfo.fs;     % Sampling frequency
pos = mrk.pos;         % Marker positions (event indices)
labels = mrk.y;        % Event labels (class labels)

% Preprocessing: Bandpass filter (0.5 - 30 Hz)
[b, a] = butter(3, [0.5 30] / (frequnce / 2), "bandpass");
signal_filtered = filter(b, a, signal);

% Common Average Reference (CAR) filtering
m = mean(signal_filtered, 2);
signal_CAR = signal_filtered - repmat(m, 1, size(signal_filtered, 2));

% Define time vector
N = size(signal, 1);  
re_time = (0:N-1) / frequnce;  

% Select Channel 33 for Visualization
ch_33_original = signal(:, 33);  
ch_33_CAR = signal_CAR(:, 33);  
ch_33_filtered = signal_filtered(:, 33);

%% Plot Original, CAR, and Filtered Signals
figure('Name', 'Original, CAR, and Filtered Signal - Ch=33');
subplot(3, 1, 1);
plot(re_time, ch_33_original, 'b', 'LineWidth', 1.3); hold on;
plot(re_time, ch_33_filtered, 'g', 'LineWidth', 1.3);
plot(re_time, ch_33_CAR, 'r', 'LineWidth', 1.3);
title('Original, CAR, and Filtered Signal - Ch=33', 'FontSize', 18);
xlabel('Time (s)', 'FontSize', 16);
ylabel('Amplitude', 'FontSize', 16);
legend({'Original', 'CAR', 'Filtered'}, 'FontSize', 14);
set(gca, 'FontSize', 16); grid on; set(gcf, 'Color', 'white');

%% Fourier Transform
N_fft = length(ch_33_original);
fft_ch_33_original = fft(ch_33_original);
fft_ch_33_filtered = fft(ch_33_filtered);
re_freq = (0:N_fft/2-1) * (frequnce / N_fft);

subplot(3, 1, 2);
plot(re_freq, abs(fft_ch_33_original(1:N_fft/2)), 'r', 'LineWidth', 1.3);
title('Fourier Transform of Ch=33', 'FontSize', 18);
xlabel('Frequency (Hz)', 'FontSize', 16);
ylabel('Magnitude', 'FontSize', 16);
xlim([0 50]);
set(gca, 'FontSize', 16); grid on; set(gcf, 'Color', 'white');

subplot(3, 1, 3);
plot(re_freq, abs(fft_ch_33_filtered(1:N_fft/2)), 'g', 'LineWidth', 1.3);
title('Filtered Signal FFT (0.5 - 30 Hz)', 'FontSize', 18);
xlabel('Frequency (Hz)', 'FontSize', 16);
ylabel('Magnitude', 'FontSize', 16);
xlim([0 50]);
set(gca, 'FontSize', 16); grid on; set(gcf, 'Color', 'white');

%% Feature Extraction
% Split data into two classes based on labels
sig1 = signal(labels == 1, :);  % Class 1
sig2 = signal(labels == -1, :); % Class 2

num_ch = size(signal, 2);  % Number of channels

% Initialize feature arrays
feat1_var = zeros(length(sig1), num_ch);
feat2_var = zeros(length(sig2), num_ch);
feat1_kur = zeros(length(sig1), num_ch);
feat2_kur = zeros(length(sig2), num_ch);

% Frequency Band Power Features
feat1_delta = zeros(length(sig1), num_ch);
feat2_delta = zeros(length(sig2), num_ch);
feat1_theta = zeros(length(sig1), num_ch);
feat2_theta = zeros(length(sig2), num_ch);
feat1_alpha = zeros(length(sig1), num_ch);
feat2_alpha = zeros(length(sig2), num_ch);
feat1_beta = zeros(length(sig1), num_ch);
feat2_beta = zeros(length(sig2), num_ch);

% Extract features for Class 1
for i_trial = 1:length(sig1)
    feat1_var(i_trial, :) = var(sig1(i_trial, :)); % Variance
    feat1_kur(i_trial, :) = kurtosis(sig1(i_trial, :)); % Kurtosis
    
    feat1_delta(i_trial, :) = bandpower(sig1(i_trial, :), frequnce, [0.5, 4]);
    feat1_theta(i_trial, :) = bandpower(sig1(i_trial, :), frequnce, [4, 8]);
    feat1_alpha(i_trial, :) = bandpower(sig1(i_trial, :), frequnce, [8, 12]);
    feat1_beta(i_trial, :) = bandpower(sig1(i_trial, :), frequnce, [12, 30]);
end

% Extract features for Class 2
for i_trial = 1:length(sig2)
    feat2_var(i_trial, :) = var(sig2(i_trial, :)); % Variance
    feat2_kur(i_trial, :) = kurtosis(sig2(i_trial, :)); % Kurtosis
    
    feat2_delta(i_trial, :) = bandpower(sig2(i_trial, :), frequnce, [0.5, 4]);
    feat2_theta(i_trial, :) = bandpower(sig2(i_trial, :), frequnce, [4, 8]);
    feat2_alpha(i_trial, :) = bandpower(sig2(i_trial, :), frequnce, [8, 12]);
    feat2_beta(i_trial, :) = bandpower(sig2(i_trial, :), frequnce, [12, 30]);
end

% Combine features from both classes
feature_var = [feat1_var; feat2_var];
feature_kur = [feat1_kur; feat2_kur];
feature_delta = [feat1_delta; feat2_delta];
feature_theta = [feat1_theta; feat2_theta];
feature_alpha = [feat1_alpha; feat2_alpha];
feature_beta = [feat1_beta; feat2_beta];

% Update labels to reflect both classes
labels = [ones(length(sig1), 1); -ones(length(sig2), 1)];

%% Visualization: Scatter Plot for Feature Space
% Alpha vs Beta
figure('Name', 'Feature Space: Alpha vs Beta');
scatter(feature_alpha(labels == 1, 1), feature_beta(labels == 1, 1), 'r', 'filled'); hold on;
scatter(feature_alpha(labels == -1, 1), feature_beta(labels == -1, 1), 'b', 'filled');
title('Feature Space: Alpha vs Beta', 'FontSize', 18);
xlabel('Alpha Power', 'FontSize', 16);
ylabel('Beta Power', 'FontSize', 16);
legend({'Class 1', 'Class 2'}, 'FontSize', 14);
grid on; set(gca, 'FontSize', 16); set(gcf, 'Color', 'white');

% Delta vs Theta
figure('Name', 'Feature Space: Delta vs Theta');
scatter(feature_delta(labels == 1, 1), feature_theta(labels == 1, 1), 'r', 'filled'); hold on;
scatter(feature_delta(labels == -1, 1), feature_theta(labels == -1, 1), 'b', 'filled');
title('Feature Space: Delta vs Theta', 'FontSize', 18);
xlabel('Delta Power (0.5-4 Hz)', 'FontSize', 16);
ylabel('Theta Power (4-8 Hz)', 'FontSize', 16);
legend({'Class 1', 'Class 2'}, 'FontSize', 14);
grid on; set(gca, 'FontSize', 16); set(gcf, 'Color', 'white');

% Kurtosis
figure('Name', 'Feature Space: Kurtosis');
scatter(feature_kur(labels == 1, 1), feature_kur(labels == 1, 2), 'r', 'filled'); hold on;
scatter(feature_kur(labels == -1, 1), feature_kur(labels == -1, 2), 'b', 'filled');
title('Feature Space: Kurtosis', 'FontSize', 18);
xlabel('Kurtosis (Class 1)', 'FontSize', 16);
ylabel('Kurtosis (Class 2)', 'FontSize', 16);
legend({'Class 1', 'Class 2'}, 'FontSize', 14);
grid on; set(gca, 'FontSize', 16); set(gcf, 'Color', 'white');

% Variance
figure('Name', 'Feature Space: Variance');
scatter(feature_var(labels == 1, 1), feature_var(labels == 1, 2), 'r', 'filled'); hold on;
scatter(feature_var(labels == -1, 1), feature_var(labels == -1, 2), 'b', 'filled');
title('Feature Space: Variance', 'FontSize', 18);
xlabel('Variance (Class 1)', 'FontSize', 16);
ylabel('Variance (Class 2)', 'FontSize', 16);
legend({'Class 1', 'Class 2'}, 'FontSize', 14);
grid on; set(gca, 'FontSize', 16); set(gcf, 'Color', 'white');
