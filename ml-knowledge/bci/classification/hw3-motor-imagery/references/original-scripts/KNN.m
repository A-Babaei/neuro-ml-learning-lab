clc; clear; close all;
% Author: A.Babaei 
% Date: 2/1/2025
% BCI Exercise 3
% Project: EEG Signal PreProcessing 
% Purpose: EEG Signal Preprocessing, Feature Extraction, and Visualization

% Load dataset
load('BCICIV_calib_ds1b_100Hz.mat')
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

%% KNN Classifier
% Select which features to use for classification (e.g., Alpha and Beta)
features = [feature_alpha(:, 1), feature_beta(:, 1)];  % You can select other features or combinations as well

% Split data into training and testing sets (70% training, 30% testing)
cv = cvpartition(length(labels), 'HoldOut', 0.3);
train_idx = training(cv);
test_idx = test(cv);

X_train = features(train_idx, :);
y_train = labels(train_idx);
X_test = features(test_idx, :);
y_test = labels(test_idx);

% Train the KNN classifier
Mdl_KNN = fitcknn(X_train, y_train, 'NumNeighbors', 5);

% Predict the class labels for the test data
y_pred = predict(Mdl_KNN, X_test);

% Evaluate the performance (confusion matrix and accuracy)
confMat = confusionmat(y_test, y_pred);
accuracy = sum(y_test == y_pred) / length(y_test) * 100;

disp('Confusion Matrix:');
disp(confMat);
disp(['Accuracy: ', num2str(accuracy), '%']);

%% Visualization: Feature Space with KNN Decision Boundaries
figure('Name', 'KNN Decision Boundaries');
gscatter(X_test(:,1), X_test(:,2), y_test, 'rb', 'xo');
hold on;
plot(X_test(y_pred == 1, 1), X_test(y_pred == 1, 2), 'go', 'MarkerSize', 8);
plot(X_test(y_pred == -1, 1), X_test(y_pred == -1, 2), 'mo', 'MarkerSize', 8);
title('KNN Classification Result', 'FontSize', 18);
xlabel('Alpha Power', 'FontSize', 16);
ylabel('Beta Power', 'FontSize', 16);
legend({'Class 1', 'Class 2', 'Predicted Class 1', 'Predicted Class 2'}, 'FontSize', 14);
grid on; set(gca, 'FontSize', 16); set(gcf, 'Color', 'white');


%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% clc; close all; clear;
% 
% load ('BCICIV_calib_ds1b_100Hz.mat')
% signal = double (cnt);
% frequnce = nfo.fs;
% pos = mrk.pos;
% labels = mrk.y;
% 
% %perprocess
% [b ,a] = butter(3,[0.5 30]/(frequnce/2),"bandpass");
% signal = filter(b,a,signal);
% 
% 
% %CAR
% m = mean(signal,2);
% signal = signal - repmat(m,1,size(signal,2));
% 
% %normalize
% % signal = normalize(signal);
% 
% ch_ind = 26:32;
% ch_ind(4) = [];
% signal = signal(:,ch_ind);
% 
% label_1 = length(find(labels == 1));
% label_2 = length(find(labels == -1));
% 
% sig1 = cell (label_1, 1);
% sig2 = cell (label_2, 1);
% 
% ind1 = 1;
% ind2 = 1;
% 
% for i_trial = 1 : length(pos)
%     idx = pos(i_trial):pos(i_trial)+4*frequnce;
% 
%     if(labels(i_trial) == 1)
%         sig1 {ind1} = signal(idx,:);
%         ind1 = ind1 + 1;
%     else
%         sig2 {ind2} = signal(idx,:);
%         ind2 = ind2 + 1;
%     end
% end
% 
% %feature
% % Var feature
% feat1_var = zeros(length(sig1),size(signal,2));
% feat2_var = zeros(length(sig2),size(signal,2));
% 
% feat1_kur = zeros(length(sig1),size(signal,2));
% feat2_kur = zeros(length(sig2),size(signal,2));
% 
% % fre_feature
% feat1_dalta = zeros(length(sig1),size(signal,2));
% feat2_dalta = zeros(length(sig1),size(signal,2));
% 
% feat1_tata = zeros(length(sig1),size(signal,2));
% feat2_tata = zeros(length(sig1),size(signal,2));
% 
% feat1_alfa = zeros(length(sig1),size(signal,2));
% feat2_alfa = zeros(length(sig1),size(signal,2));
% 
% feat1_beta = zeros(length(sig1),size(signal,2));
% feat2_beta = zeros(length(sig1),size(signal,2));
% 
% for i_trial = 1:label_2
% 
%     feat1_var (i_trial,:) = var(sig1{i_trial});
%     feat1_kur (i_trial,:) = kurtosis(sig1{i_trial});
% 
%     feat1_dalta (i_trial,:) = bandpower(sig1{i_trial},frequnce,[0.5,4]);
%     feat1_tata (i_trial,:) = bandpower(sig1{i_trial},frequnce,[4,8]);
%     feat1_alfa (i_trial,:) = bandpower(sig1{i_trial},frequnce,[8,12]);
%     feat1_beta (i_trial,:) = bandpower(sig1{i_trial},frequnce,[12,30]);
% end
% 
% for i_trial = 1:label_1
% 
%     feat2_var(i_trial,:) = var(sig2{i_trial});
%     feat2_kur (i_trial,:) = kurtosis(sig2{i_trial});
% 
%     feat2_dalta (i_trial,:) = bandpower(sig2{i_trial},frequnce,[0.5,4]);
%     feat2_tata (i_trial,:) = bandpower(sig2{i_trial},frequnce,[4,8]);
%     feat2_alfa (i_trial,:) = bandpower(sig2{i_trial},frequnce,[8,12]);
%     feat2_beta (i_trial,:) = bandpower(sig2{i_trial},frequnce,[12,30]);
% end
% 
% feature_var_kur = [feat1_var; feat2_kur];
% 
% feature_dalta_var = [feat1_dalta; feat2_var];
% 
% feature_tata_kur = [feat1_tata; feat2_kur];
% 
% feature_alfa_beta = [feat1_alfa; feat2_beta];
% 
% 
% labels = [ones(label_1,1); -ones(label_2,1)];
% 
% %validation
% 
% k = 10;
% inds = crossvalind('kfold', labels, k);
% acc = [];
% for i_fold = 1:k
%     test = (inds == i_fold);
%     train = ~test;
% 
%     featureTrain_var_kur = feature_var_kur(train, :);
% 
%     featureTrain_dalta_var = feature_dalta_var(train, :);
%     featureTrain_tata_kur = feature_tata_kur(train, :);
%     featureTrain_alfa_beta = feature_alfa_beta(train, :);
% 
%     featureTest_var_kur = feature_var_kur(test, :);
% 
%     featureTest_dalta_var = feature_dalta_var(test, :);
%     featureTest_tata_kur = feature_tata_kur(test, :);
%     featureTest_alfa_beta = feature_alfa_beta(test, :);
% 
%     labelsTrain = labels(train);
%     labelsTest = labels(test);
%     % class
%     Model_var_kur_knn = fitcknn(featureTrain_var_kur, labelsTrain, 'NumNeighbors',5);
% 
%     Model_dalta_var_knn = fitcknn(featureTrain_dalta_var, labelsTrain, 'NumNeighbors',5);
%     Model_tata_kur_knn = fitcknn(featureTrain_tata_kur, labelsTrain, 'NumNeighbors',5);
%     Model_alfa_beta_knn = fitcknn(featureTrain_alfa_beta, labelsTrain, 'NumNeighbors',5);
% 
%     class_var_kur_knn = predict(Model_var_kur_knn, featureTest_var_kur);
% 
%     class_dalta_var_knn = predict(Model_dalta_var_knn, featureTest_dalta_var);
%     class_tata_kur_knn = predict(Model_tata_kur_knn, featureTest_tata_kur);
%     class_alfa_beta_knn = predict(Model_alfa_beta_knn, featureTest_alfa_beta);
% 
%     acc_var_kur_knn(i_fold) = length(find(class_var_kur_knn == labelsTest)) / length(labelsTest) * 100;
% 
%     acc_dalta_var_knn(i_fold) = length(find(class_dalta_var_knn == labelsTest)) / length(labelsTest) * 100;
%     acc_tata_kur_knn(i_fold) = length(find(class_tata_kur_knn == labelsTest)) / length(labelsTest) * 100;
%     acc_alfa_beta_knn(i_fold) = length(find(class_alfa_beta_knn == labelsTest)) / length(labelsTest) * 100;
% end
% acc_all_knn = [mean(acc_var_kur_knn),mean(acc_dalta_var_knn),mean(acc_tata_kur_knn),mean(acc_alfa_beta_knn)];
% std_all_knn = [std(acc_var_kur_knn),std(acc_dalta_var_knn),std(acc_tata_kur_knn),std(acc_alfa_beta_knn)];
