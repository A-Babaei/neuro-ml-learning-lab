clc; clear; close all;
% Author: A.Babaei 
% Date: 2/1/2025
% BCI Exercise 3
% Project: EEG Signal Processing and Classification
% Purpose: Preprocess EEG signals, extract features, and classify using SVM

%% Load and Initialize Data
% Load EEG dataset
D = load('BCICIV_calib_ds1b_100Hz.mat');
fs = 100; % Sampling frequency (Hz)
eeg_data = double(D.cnt); % EEG data (convert to double precision)
pos = D.mrk.pos; % Trial start positions
labels = D.mrk.y; % Trial labels (1 or -1)

% Constants
freq_band = [0.5 48]; % Frequency range for EEG data
ch_index = 26:32; % Selected channels
ch_index(4) = []; % Exclude channel 4
new_eeg = eeg_data(:, ch_index); % Filter EEG data for selected channels

% Standardize EEG data (z-score normalization)
eeg_filt_Normalized = zscore(eeg_data);

%% Separate Trials into Classes
% Find number of trials for each class
n1 = sum(labels == 1); % Class 1 (positive)
n2 = sum(labels == -1); % Class -1 (negative)
sig1 = cell(n1, 1); % Trials for Class 1
sig2 = cell(n2, 1); % Trials for Class -1

% Separate trials into sig1 and sig2
ind1 = 1; ind2 = 1;
for i_trial = 1:length(pos)
    idx = pos(i_trial):(pos(i_trial) + 4 * fs); % Trial segment (4 seconds)
    if labels(i_trial) == 1
        sig1{ind1} = new_eeg(idx, :); % Store trial for Class 1
        ind1 = ind1 + 1;
    else
        sig2{ind2} = new_eeg(idx, :); % Store trial for Class -1
        ind2 = ind2 + 1;
    end
end

%% Feature Extraction
% Define frequency bands
alpha_band = [8 12]; % Alpha band (Hz)
beta_band = [12 30]; % Beta band (Hz)
theta_band = [4 8]; % Theta band (Hz)
delta_band = [0.5 4]; % Delta band (Hz)

% Ensure all trials have the same length
common_trial_length = min(cellfun(@(x) size(x, 1), sig1));
sig1 = cellfun(@(x) x(1:common_trial_length, :), sig1, 'UniformOutput', false);
sig2 = cellfun(@(x) x(1:common_trial_length, :), sig2, 'UniformOutput', false);

% Compute features: Bandpower, Variance, and Kurtosis
feat1 = cellfun(@(x) bandpower(mean(x, 2), fs, alpha_band), sig1);
feat2 = cellfun(@(x) bandpower(mean(x, 2), fs, alpha_band), sig2);
feat11 = cellfun(@(x) bandpower(mean(x, 2), fs, delta_band), sig1);
feat22 = cellfun(@(x) bandpower(mean(x, 2), fs, delta_band), sig2);
feat3 = cellfun(@(x) var(mean(x, 2)), sig1);
feat4 = cellfun(@(x) var(mean(x, 2)), sig2);
feat5 = cellfun(@(x) kurtosis(mean(x, 2)), sig1);
feat6 = cellfun(@(x) kurtosis(mean(x, 2)), sig2);

% Combine features into matrices
feature1 = [feat1; feat2];
feature2 = [feat11; feat22];
feature3 = [feat3; feat4];
feature4 = [feat5; feat6];

% Prepare labels for classification
labels_combined = [ones(n1, 1); -ones(n2, 1)];

% Combine all features into a single matrix
feature = [feature3, feature1];
Data = [feature, labels_combined];

%% Data Preparation: Feature Selection and Shuffling
% Keep selected feature columns
columns_to_keep = [1, 2, 3, 4, 5, 6, 7, 13];
columns_to_delete = setdiff(1:size(Data, 2), columns_to_keep);
Data(:, columns_to_delete) = [];

% Shuffle the data
num_rows = size(Data, 1);
random_indices = randperm(num_rows); % Random permutation
Shuffled_Data = Data(random_indices, :);

% Extract features and labels
Labels = Shuffled_Data(:, end);
Feature = Shuffled_Data(:, 1:end-1);

%% Classification: SVM with Cross-Validation
% Perform 10-fold cross-validation
K = 10;
inds = crossvalind('kfold', Labels, K);
allYPred = [];
allLabelsTest = [];

for i_fold = 1:K
    % Split data into training and testing sets
    test = (inds == i_fold);
    train = ~test;
    featureTrain = Feature(train, :);
    featureTest = Feature(test, :);
    labelsTrain = Labels(train);
    labelsTest = Labels(test);

    % Train SVM model
    SVMModel = fitcsvm(featureTrain, labelsTrain);

    % Test SVM model
    YPred = predict(SVMModel, featureTest);
    allYPred = [allYPred; YPred];
    allLabelsTest = [allLabelsTest; labelsTest];
end

% Compute Accuracy
Accuracy = sum(allYPred == allLabelsTest) / numel(allLabelsTest) * 100;
disp(['Accuracy: ', num2str(Accuracy), '%']);

%% Compute and Plot ROC Curve
[X, Y, T, AUC] = perfcurve(allLabelsTest, allYPred, 1); % Positive class is 1

% Plot ROC Curve
figure('Name', 'ROC Curve');
plot(X, Y, 'LineWidth', 1.5);
xlabel('False Positive Rate', 'FontSize', 12);
ylabel('True Positive Rate', 'FontSize', 12);
title(['ROC Curve (AUC = ' num2str(AUC) ')'], 'FontSize', 14);
grid on;

%% Compute and Display Confusion Matrix
C = confusionmat(allLabelsTest, allYPred, 'Order', [1, -1]); % Specify class order
figure('Name', 'Confusion Matrix');
confusionchart(C);
title('Confusion Matrix');
