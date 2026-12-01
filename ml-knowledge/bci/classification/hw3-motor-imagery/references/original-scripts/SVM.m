clc; clear; close all;

% Author: A.Babaei 
% Date: 27/1/2025 Time: 11:05
% BCI Exercise 3 - Classification EEG Data
%% Load Data
D = load('BCICIV_calib_ds1b_100Hz.mat');
fs = 100;
pos = D.mrk.pos;
labels = D.mrk.y;
eeg_data = double(D.cnt);

% Normalize EEG data by z-score
for i = 1:size(eeg_data, 2)
    eeg_filt_Normalized(:, i) = (eeg_data(:, i) - mean(eeg_data(:, i))) / std(eeg_data(:, i));
end

ch_index = 26:32;
ch_index(4) = []; % Removing channel 29, if needed

new_eeg = eeg_data(:, ch_index);
% new_eeg = eeg_filt_Normalized(:, ch_index); % Uncomment if you need normalized data

n1 = length(find(labels == 1));
n2 = length(find(labels == -1));
sig1 = cell(n1, 1);
sig2 = cell(n2, 1);
ind1 = 1;
ind2 = 1;

for i_trial = 1:length(pos)
    idx = pos(i_trial): pos(i_trial) + 4 * fs;
    if (labels(i_trial) == 1)
        sig1{ind1} = new_eeg(idx, :);
        ind1 = ind1 + 1;
    else
        sig2{ind2} = new_eeg(idx, :);
        ind2 = ind2 + 1;
    end
end

feat1 = zeros(length(sig1), size(new_eeg, 2));
feat2 = zeros(length(sig2), size(new_eeg, 2));
feat11 = zeros(length(sig1), size(new_eeg, 2));
feat22 = zeros(length(sig2), size(new_eeg, 2));
Fs = 100;

alpha_band = [8 12];
beta_band = [12 30];
theta_band = [4 8];
delta_band = [0.5 4];

common_trial_length = min(cellfun(@length, sig1));

%% Feature extraction:
% Bandpower 
for i = 1:n2
    eeg_data2 = sig1{i};
    eeg_data3 = sig2{i};
    eeg_data2 = eeg_data2(1:common_trial_length);
    eeg_data3 = eeg_data3(1:common_trial_length);
    feat1(i) = bandpower(eeg_data2, fs, alpha_band);
    feat2(i) = bandpower(eeg_data3, fs, alpha_band);
    feat11(i) = bandpower(eeg_data2, fs, delta_band);
    feat22(i) = bandpower(eeg_data3, fs, delta_band);
end

%% Variance
for i_trial = 1:n2
    feat3(i_trial, :) = var(sig2{i_trial});
end
for i_trial = 1:n1
    feat4(i_trial, :) = var(sig1{i_trial});
end

%% Kurtosis
for i_trial = 1:n1
    feat5(i_trial, :) = kurtosis(sig1{i_trial});
end
for i_trial = 1:n2
    feat6(i_trial, :) = kurtosis(sig2{i_trial});
end

%% Combine features
labels = [ones(n1, 1); -ones(n2, 1)];
feature1 = [feat1; feat2];
feature2 = [feat11; feat22];
feature3 = [feat3; feat4];
feature4 = [feat5; feat6];
feature = [feature3, feature1];

%% Shuffle the data
rng(42);
Data = [feature, labels];
num_rows = size(Data, 1);
random_indices = randperm(num_rows);
Shuffled_Data = Data(random_indices, :);
Labels = Shuffled_Data(:, end);
Feature = Shuffled_Data(:, 1:end-1);

%% K-fold cross-validation setup
K = 10;
inds = crossvalind('Kfold', Labels, K);

Accuracy = [];
allYPred = [];
allLabelsTest = [];

% Cross-validation
for i_fold = 1:K
    test = (inds == i_fold);
    train = ~test;
    
    featureTrain = Feature(train, :);
    featureTest = Feature(test, :);
    labelsTrain = Labels(train);
    labelsTest = Labels(test);
    
    % SVM model fitting
    SVMModel = fitcsvm(featureTrain, labelsTrain);
    
    % Predict with SVM
    YPred = predict(SVMModel, featureTest);
    
    % Collect predictions and true labels
    allYPred = [allYPred; YPred];
    allLabelsTest = [allLabelsTest; labelsTest];
end

% Accuracy Calculation
Accuracy = sum(allYPred == allLabelsTest) / numel(allLabelsTest) * 100;
disp(['Accuracy of SVM Method: ', num2str(Accuracy), '%']);

% Compute ROC curve
[X, Y, ~, ~] = perfcurve(allLabelsTest, allYPred, 1);  % '1' represents the positive class label
% Plot ROC curve
figure;
plot(X, Y);
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title('ROC Curve');

% Compute confusion matrix
C = confusionmat(allLabelsTest, allYPred, 'order', [1, -1]);
% Display confusion matrix
figure;
confusionchart(C);

%% Helper Function to visualize SVM classification results
function visualize_svm_results(featureTest, labelsTest, yPred)
    % نمایش داده‌های واقعی و پیش‌بینی شده در فضای ویژگی
    figure;
    hold on;
    scatter(featureTest(labelsTest == 1, 1), featureTest(labelsTest == 1, 2), 'r', 'filled'); % Class 1: Red
    scatter(featureTest(labelsTest == -1, 1), featureTest(labelsTest == -1, 2), 'b', 'filled'); % Class 2: Blue
    
    % نمایش پیش‌بینی‌ها
    scatter(featureTest(yPred == 1, 1), featureTest(yPred == 1, 2), 'r', 'MarkerEdgeColor', 'b', 'MarkerFaceColor', 'none', 'LineWidth', 2); % Predicted Class 1
    scatter(featureTest(yPred == -1, 1), featureTest(yPred == -1, 2), 'b', 'MarkerEdgeColor', 'r', 'MarkerFaceColor', 'none', 'LineWidth', 2); % Predicted Class 2
    
    title('SVM Classification Results', 'FontSize', 18);
    xlabel('Feature 1 (e.g., Alpha Power)', 'FontSize', 16);
    ylabel('Feature 2 (e.g., Beta Power)', 'FontSize', 16);
    legend({'True Class 1', 'True Class 2', 'Predicted Class 1', 'Predicted Class 2'}, 'FontSize', 14);
    grid on;
    set(gca, 'FontSize', 16);
    set(gcf, 'Color', 'white');
    hold off;
end

for i_fold = 1:K
    test = (inds == i_fold);
    train = ~test;
    
    featureTrain = Feature(train, :);
    featureTest = Feature(test, :);
    labelsTrain = Labels(train);
    labelsTest = Labels(test);
    
    % SVM model fitting
    SVMModel = fitcsvm(featureTrain, labelsTrain);
    
    % Predict with SVM
    YPred = predict(SVMModel, featureTest);
    
    % Collect predictions and true labels
    allYPred = [allYPred; YPred];
    allLabelsTest = [allLabelsTest; labelsTest];
    
    % Check if it's the last fold
    if i_fold == K
        % Visualize SVM classification results for the last fold
        visualize_svm_results(featureTest, labelsTest, YPred);  % نمایش فقط برای آخرین fold
    end
end

% Accuracy Calculation
Accuracy = sum(allYPred == allLabelsTest) / numel(allLabelsTest) * 100;
disp(['Accuracy of SVM Method: ', num2str(Accuracy), '%']);

% Compute ROC curve
[X, Y, T, AUC] = perfcurve(allLabelsTest, allYPred, 1);  % '1' represents the positive class label
% Plot ROC curve
figure;
plot(X, Y);
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title('ROC Curve');

% Compute confusion matrix
C = confusionmat(allLabelsTest, allYPred, 'order', [1, -1]); % Define the order of classes explicitly
% Display confusion matrix
figure;
confusionchart(C);

