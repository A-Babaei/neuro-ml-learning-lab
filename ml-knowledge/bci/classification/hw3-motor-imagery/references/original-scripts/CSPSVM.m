% Clear environment
clc;
clear;
close all;

% Load dataset
load('BCICIV_calib_ds1b_100Hz.mat');
signal = double(cnt);  % EEG data (samples x channels)
frequnce = nfo.fs;     % Sampling frequency
pos = mrk.pos;         % Marker positions (event indices)
labels = mrk.y;        % Event labels (class labels)

% Preprocess: Bandpass filter (0.5 - 30 Hz)
[b, a] = butter(3, [0.5 30] / (frequnce / 2), 'bandpass');
signal = filter(b, a, signal);

% Common Average Reference (CAR)
m = mean(signal, 2);
signal = signal - repmat(m, 1, size(signal, 2));

% Channel selection
ch_ind = 26:32;
ch_ind(4) = [];  % Remove a channel if needed
signal = signal(:, ch_ind);

% Split data into two classes based on labels
label_1 = sum(labels == 1);
label_2 = sum(labels == -1);
sig1 = cell(label_1, 1);
sig2 = cell(label_2, 1);

ind1 = 1;
ind2 = 1;

for i_trial = 1:length(pos)
    idx = pos(i_trial):pos(i_trial) + 4 * frequnce;
    if labels(i_trial) == 1
        sig1{ind1} = signal(idx, :);
        ind1 = ind1 + 1;
    else
        sig2{ind2} = signal(idx, :);
        ind2 = ind2 + 1;
    end
end

% Initialize feature matrices
feat1_var = zeros(length(sig1), size(signal, 2));
feat2_var = zeros(length(sig2), size(signal, 2));

feat1_kur = zeros(length(sig1), size(signal, 2));
feat2_kur = zeros(length(sig2), size(signal, 2));

feat1_delta = zeros(length(sig1), size(signal, 2));
feat2_delta = zeros(length(sig2), size(signal, 2));

feat1_theta = zeros(length(sig1), size(signal, 2));
feat2_theta = zeros(length(sig2), size(signal, 2));

feat1_alpha = zeros(length(sig1), size(signal, 2));
feat2_alpha = zeros(length(sig2), size(signal, 2));

feat1_beta = zeros(length(sig1), size(signal, 2));
feat2_beta = zeros(length(sig2), size(signal, 2));

% Extract features for Class 1 (sig1)
for i = 1:label_1
    feat1_var(i, :) = var(sig1{i});   % Variance
    feat1_kur(i, :) = kurtosis(sig1{i});  % Kurtosis

    feat1_delta(i, :) = bandpower(sig1{i}, frequnce, [0.5, 4]);
    feat1_theta(i, :) = bandpower(sig1{i}, frequnce, [4, 8]);
    feat1_alpha(i, :) = bandpower(sig1{i}, frequnce, [8, 12]);
    feat1_beta(i, :) = bandpower(sig1{i}, frequnce, [12, 30]);
end

% Extract features for Class 2 (sig2)
for i = 1:label_2
    feat2_var(i, :) = var(sig2{i});   % Variance
    feat2_kur(i, :) = kurtosis(sig2{i});  % Kurtosis

    feat2_delta(i, :) = bandpower(sig2{i}, frequnce, [0.5, 4]);
    feat2_theta(i, :) = bandpower(sig2{i}, frequnce, [4, 8]);
    feat2_alpha(i, :) = bandpower(sig2{i}, frequnce, [8, 12]);
    feat2_beta(i, :) = bandpower(sig2{i}, frequnce, [12, 30]);
end

% Combine features
feature_var = [feat1_var; feat2_var];
feature_kur = [feat1_kur; feat2_kur];
feature_delta = [feat1_delta; feat2_delta];
feature_theta = [feat1_theta; feat2_theta];
feature_alpha = [feat1_alpha; feat2_alpha];
feature_beta = [feat1_beta; feat2_beta];

% Update labels to reflect both classes
labels = [ones(label_1, 1); -ones(label_2, 1)];

% Shuffle the data
rng(42);
Data = [feature_var, feature_kur, feature_delta, feature_theta, feature_alpha, feature_beta, labels];
num_rows = size(Data, 1);
random_indices = randperm(num_rows);
Shuffled_Data = Data(random_indices, :);
Labels = Shuffled_Data(:, end);
Feature = Shuffled_Data(:, 1:end-1);

% Cross-validation setup
k = 5;
inds = crossvalind('kfold', Labels, k);
acc_var_svm = [];
acc_kur_svm = [];
acc_delta_svm = [];
acc_theta_svm = [];
acc_alpha_svm = [];
acc_beta_svm = [];

% Cross-validation loop
for i_fold = 1:k
    test = (inds == i_fold);
    train = ~test;

    % Split training and testing data for each feature
    featureTrain_var = Feature(train, 1:size(feat1_var, 2));
    featureTrain_kur = Feature(train, size(feat1_var, 2)+1:size(feat1_var, 2)+size(feat1_kur, 2));
    featureTrain_delta = Feature(train, size(feat1_var, 2)+size(feat1_kur, 2)+1:size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2));
    featureTrain_theta = Feature(train, size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+1:size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+size(feat1_theta, 2));
    featureTrain_alpha = Feature(train, size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+size(feat1_theta, 2)+1:size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+size(feat1_theta, 2)+size(feat1_alpha, 2));
    featureTrain_beta = Feature(train, size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+size(feat1_theta, 2)+size(feat1_alpha, 2)+1:end-1);

    featureTest_var = Feature(test, 1:size(feat1_var, 2));
    featureTest_kur = Feature(test, size(feat1_var, 2)+1:size(feat1_var, 2)+size(feat1_kur, 2));
    featureTest_delta = Feature(test, size(feat1_var, 2)+size(feat1_kur, 2)+1:size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2));
    featureTest_theta = Feature(test, size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+1:size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+size(feat1_theta, 2));
    featureTest_alpha = Feature(test, size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+size(feat1_theta, 2)+1:size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+size(feat1_theta, 2)+size(feat1_alpha, 2));
    featureTest_beta = Feature(test, size(feat1_var, 2)+size(feat1_kur, 2)+size(feat1_delta, 2)+size(feat1_theta, 2)+size(feat1_alpha, 2)+1:end-1);

    % CSP projection for each feature set
    [W_var, ~, ~] = csp(featureTrain_var, featureTrain_var);  % CSP for variance
    [W_kur, ~, ~] = csp(featureTrain_kur, featureTrain_kur);  % CSP for kurtosis
    [W_delta, ~, ~] = csp(featureTrain_delta, featureTrain_delta);  % CSP for delta
    [W_theta, ~, ~] = csp(featureTrain_theta, featureTrain_theta);  % CSP for theta
    [W_alpha, ~, ~] = csp(featureTrain_alpha, featureTrain_alpha);  % CSP for alpha
    [W_beta, ~, ~] = csp(featureTrain_beta, featureTrain_beta);     % CSP for beta

    % Ensure correct dimensions for CSP projection
    [n_channels_W, ~] = size(W_var);
    if size(W_var, 1) ~= size(featureTrain_var, 2)
        W_var = W_var(1:n_channels_W, 1:n_channels_W);
    end

    % Ensure consistent sizes between features and projections
    acc_var_svm(i_fold) = acc_var_svm(i_fold) + size(featureTrain_var); % Continue
end