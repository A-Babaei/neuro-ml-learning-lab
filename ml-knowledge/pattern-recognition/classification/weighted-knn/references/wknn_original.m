% clc
% clear
% close all

%% WKNN
% Load the training data
load datatrain;

% Separate data into groups
data1 = data(:, group == 1);
data2 = data(:, group == 2);
data3 = data(:, group == 3);

% Plot the training data
figure;
plot(data1(1, :), data1(2, :), 'bs', 'linewidth', 2, ...
    'markersize', 10, 'markerfacecolor', [0.5, 0.5, 0.5]);
hold on;
plot(data2(1, :), data2(2, :), 'mo', 'linewidth', 2, ...
    'markersize', 10, 'markerfacecolor', [1, 0.5, 0.5]);
plot(data3(1, :), data3(2, :), 'y^', 'linewidth', 0.1, ...
    'markersize', 10, 'markerfacecolor', [1, 0.75, 0]);

% Test data point
xtest = [0.8; 0];
plot(xtest(1, :), xtest(2, :), 'x', 'linewidth', 5, ...
    'markersize', 20, 'markeredgecolor', [1, 0.3, 0.3]);
grid on;

%% Step 1: Determine Number of Neighbors (k)
k = 15;  % Set the number of neighbors

%% Step 2: Calculate Distance between xtest and train data
A = xtest;
dis = zeros(1, size(data, 2)); % Initialize distance vector
for i = 1:size(data, 2)
    B = data(:, i);
    dis(i) = sqrt(sum((A - B).^2)); % Euclidean distance
end

%% Step 3: Sort Distance
[dis, ind] = sort(dis); % Sort distances

%% Step 4: Find k Nearest Neighbors
NN = data(:, ind(1:k));  % Get the k nearest neighbors
plot(NN(1, :), NN(2, :), 'og', 'linewidth', 2, ...
    'markersize', 20);

NN_Labels = group(ind(1:k));  % Get labels of nearest neighbors
D = dis(1:k);  % Get distances to nearest neighbors
Y = unique(group);  % Get unique class labels
numClass = numel(Y);  % Get number of classes

%% Step 5: Weighted Voting (Classify xtest)
sigma = 5;  % Bandwidth for the Gaussian kernel
w = (1 / sqrt(2 * pi)) * exp(- (D.^2) / sigma); % Calculate weights
ind0 = find(D == 0);
w(ind0) = 1;  % Handle zero distance
ind = find(D ~= 0);
w(ind) = w(ind) / (sum(w) + eps);  % Normalize weights

N = zeros(1, numClass);  % Initialize vector to store weighted votes
for i = 1:numClass
    N(i) = sum(w .* (NN_Labels == Y(i)));  % Calculate weighted votes for each class
end

[mx, indx] = max(N);  % Find the class with the maximum weighted vote
output = Y(indx);  % Assign the class label to xtest

% Uncomment the following lines to visualize the weighted voting process
% for i = 1:k
%     x = [xtest, NN(:, i)];
%     plot(x(1, :), x(2, :), '-k', 'linewidth', 2);
%     xpos = mean(x(1, :));
%     ypos = mean(x(2, :));
%     text(xpos, ypos, ['w: ', num2str(w(i))], 'fontsize', 10);
%     drawnow;
% end

% Figure to plot weights
figure;
plot(1:k, w, 'b', 'linewidth', 2);
hold on;
plot(1:k, w, 'or', 'linewidth', 2);

%%
function [MDL] = myknntrain(datatrain, dtrain, k, Distance)
% Distance= Euclidean ,Cityblock,Chebychev,Minkowski,Cosine,Correlation
% This function trains a KNN model.

MDL.datatrain = datatrain;
MDL.dtrain = dtrain;
MDL.NumNeighbors = k;
MDL.Distance = Distance;
Y = unique(dtrain);
MDL.Y = Y;
end

%%
function [output] = mywknnclassify5(MDL, datatest)
% This function classifies test data using a weighted KNN model.

datatrain = MDL.datatrain;
dtrain = MDL.dtrain;

%% Step 1: Determine Number of Neighbors (k)
k = MDL.NumNeighbors;
Distance = MDL.Distance;
Y = MDL.Y;

switch (Distance)
    case 'Euclidean'
        output = zeros(1, size(datatest, 2));
        for i = 1:size(datatest, 2)
            A = datatest(:, i);
            %% Step 2: Calculate distance between xtest and train data
            dis = zeros(1, size(datatrain, 2));
            for j = 1:size(datatrain, 2)
                B = datatrain(:, j);
                dis(j) = sqrt(sum((A - B).^2)); % Euclidean distance
            end
            %% Step 3: Sort distance
            [dis, ind] = sort(dis);
            %% Step 4: Find k nearest neighbors from train data to xtest
            NN_Labels = dtrain(ind(1:k));
            D = dis(1:k) / (dis(k + 1) + eps);  % Normalize distance
            numClass = numel(Y);

            w = 1 ./ (D + eps);  % Calculate weights
            ind0 = find(D == 0);
            w(ind0) = 1;  % Handle zero distance
            ind1_1 = find(D ~= 0);
            w(ind1_1) = w(ind1_1) / (sum(w) + eps);  % Normalize weights

            %% Step 5: Voting (classify xtest)
            N = zeros(1, numClass);
            for n = 1:numClass
                N(n) = sum(w .* (NN_Labels == Y(n)));  % Calculate weighted votes
            end
            [mx, indx] = max(N);
            output(i) = Y(indx);  % Assign the class label
        end
    case 'Cityblock'
        output = zeros(1, size(datatest, 2));
        for i = 1:size(datatest, 2)
            A = datatest(:, i);
            %% Step 2: Calculate distance between xtest and train data
            dis = zeros(1, size(datatrain, 2));
            for j = 1:size(datatrain, 2)
                B = datatrain(:, j);
                dis(j) = sum(abs(A - B));  % Cityblock distance
            end
            %% Step 3: Sort distance
            [dis, ind] = sort(dis);
            %% Step 4: Find k nearest neighbors from train data to xtest
            NN_Labels = dtrain(ind(1:k));
            D = dis(1:k) / (dis(k + 1) + eps);  % Normalize distance
            numClass = numel(Y);

            w = 1 ./ (D + eps);  % Calculate weights
            ind0 = find(D == 0);
            w(ind0) = 1;  % Handle zero distance
            ind1_1 = find(D ~= 0);
            w(ind1_1) = w(ind1_1) / (sum(w) + eps);  % Normalize weights

            %% Step 5: Voting (classify xtest)
            N = zeros(1, numClass);
            for n = 1:numClass
                N(n) = sum(w .* (NN_Labels == Y(n)));  % Calculate weighted votes
            end
            [mx, indx] = max(N);
            output(i) = Y(indx);  % Assign the class label
        end
    case 'Chebychev'
        output = zeros(1, size(datatest, 2));
        for i = 1:size(datatest, 2)
            A = datatest(:, i);
            %% Step 2: Calculate distance between xtest and train data
            dis = zeros(1, size(datatrain, 2));
            for j = 1:size(datatrain, 2)
                B = datatrain(:, j);
                dis(j) = max(abs(A - B));  % Chebychev distance
            end
            %% Step 3: Sort distance
            [dis, ind] = sort(dis);
            %% Step 4: Find k nearest neighbors from train data to xtest
            NN_Labels = dtrain(ind(1:k));
            D = dis(1:k) / (dis(k + 1) + eps);  % Normalize distance
            numClass = numel(Y);

            w = 1 ./ (D + eps);  % Calculate weights
            ind0 = find(D == 0);
            w(ind0) = 1;  % Handle zero distance
            ind1_1 = find(D ~= 0);
            w(ind1_1) = w(ind1_1) / (sum(w) + eps);  % Normalize weights

            %% Step 5: Voting (classify xtest)
            N = zeros(1, numClass);
            for n = 1:numClass
                N(n) = sum(w .* (NN_Labels == Y(n)));  % Calculate weighted votes
            end
            [mx, indx] = max(N);
            output(i) = Y(indx);  % Assign the class label
        end
    case 'Minkowski'
        p = 5;  % Set the Minkowski exponent
        output = zeros(1, size(datatest, 2));
        for i = 1:size(datatest, 2)
            A = datatest(:, i);
            %% Step 2: Calculate distance between xtest and train data
            dis = zeros(1, size(datatrain, 2));
            for j = 1:size(datatrain, 2)
                B = datatrain(:, j);
                dis(j) = nthroot(sum(abs(A - B).^p), p);  % Minkowski distance
            end
            %% Step 3: Sort distance
            [dis, ind] = sort(dis);
            %% Step 4: Find k nearest neighbors from train data to xtest
            NN_Labels = dtrain(ind(1:k));
            D = dis(1:k) / (dis(k + 1) + eps);  % Normalize distance
            numClass = numel(Y);

            w = 1 ./ (D + eps);  % Calculate weights
            ind0 = find(D == 0);
            w(ind0) = 1;  % Handle zero distance
            ind1_1 = find(D ~= 0);
            w(ind1_1) = w(ind1_1) / (sum(w) + eps);  % Normalize weights

            %% Step 5: Voting (classify xtest)
            N = zeros(1, numClass);
            for n = 1:numClass
                N(n) = sum(w .* (NN_Labels == Y(n)));  % Calculate weighted votes
            end
            [mx, indx] = max(N);
            output(i) = Y(indx);  % Assign the class label
        end
    case 'Cosine'
        output = zeros(1, size(datatest, 2));
        for i = 1:size(datatest, 2)
            A = datatest(:, i);
            %% Step 2: Calculate distance between xtest and train data
            dis = zeros(1, size(datatrain, 2));
            for j = 1:size(datatrain, 2)
                B = datatrain(:, j);
                dis(j) = 1 - ((A' * B) / sqrt((A' * A) * (B' * B)));  % Cosine distance
            end
            %% Step 3: Sort distance
            [dis, ind] = sort(dis);
            %% Step 4: Find k nearest neighbors from train data to xtest
            NN_Labels = dtrain(ind(1:k));
            D = dis(1:k) / (dis(k + 1) + eps);  % Normalize distance
            numClass = numel(Y);

            w = 1 ./ (D + eps);  % Calculate weights
            ind0 = find(D == 0);
            w(ind0) = 1;  % Handle zero distance
            ind1_1 = find(D ~= 0);
            w(ind1_1) = w(ind1_1) / (sum(w) + eps);  % Normalize weights

            %% Step 5: Voting (classify xtest)
            N = zeros(1, numClass);
            for n = 1:numClass
                N(n) = sum(w .* (NN_Labels == Y(n)));  % Calculate weighted votes
            end
            [mx, indx] = max(N);
            output(i) = Y(indx);  % Assign the class label
        end
    case 'Correlation'
        output = zeros(1, size(datatest, 2));
        for i = 1:size(datatest, 2)
            A = datatest(:, i);
            %% Step 2: Calculate distance between xtest and train data
            dis = zeros(1, size(datatrain, 2));
            for j = 1:size(datatrain, 2)
                B = datatrain(:, j);
                dis(j) = 1 - corr(A, B);  % Correlation distance
            end
            %% Step 3: Sort distance
            [dis, ind] = sort(dis);
            %% Step 4: Find k nearest neighbors from train data to xtest
            NN_Labels = dtrain(ind(1:k));
            D = dis(1:k) / (dis(k + 1) + eps);  % Normalize distance
            numClass = numel(Y);

            w = 1 ./ (D + eps);  % Calculate weights
            ind0 = find(D == 0);
            w(ind0) = 1;  % Handle zero distance
            ind1_1 = find(D ~= 0);
            w(ind1_1) = w(ind1_1) / (sum(w) + eps);  % Normalize weights

            %% Step 5: Voting (classify xtest)
            N = zeros(1, numClass);
            for n = 1:numClass
                N(n) = sum(w .* (NN_Labels == Y(n)));  % Calculate weighted votes
            end
            [mx, indx] = max(N);
            output(i) = Y(indx);  % Assign the class label
        end
    otherwise
        error('Not a defined correct name for Distance');
end
end