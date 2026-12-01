function features = FBCSP(signal, labels, frequnce, bands, num_features)
% FBcsp: Filter Bank Common Spatial Pattern
% Inputs:
%   signal       - EEG signal (samples x channels)
%   labels       - Labels for each trial (1 or -1)
%   frequnce     - Sampling frequency
%   bands        - Frequency bands as [low_freq high_freq; ...]
%   num_features - Number of CSP features to select from each band
% Outputs:
%   features     - Combined CSP features from all bands (trials x features)

    % Initialize feature matrix
    num_trials = size(signal, 1);
    num_channels = size(signal, 2);
    num_bands = size(bands, 1);
    features = [];

    for b = 1:num_bands
        % Bandpass filter for the current band
        [b_filt, a_filt] = butter(3, bands(b, :) / (frequnce / 2), 'bandpass');
        signal_filtered = filter(b_filt, a_filt, signal);

        % Segment trials
        class1_indices = labels == 1;
        class2_indices = labels == -1;

        class1_data = signal_filtered(class1_indices, :);
        class2_data = signal_filtered(class2_indices, :);

        % Reshape data for CSP (samples x channels x trials)
        class1_data = reshape(class1_data, [], num_channels, sum(class1_indices));
        class2_data = reshape(class2_data, [], num_channels, sum(class2_indices));

        % Apply CSP
        [W, ~] = csp([class1_data; class2_data], ...
                     [ones(sum(class1_indices), 1); 2 * ones(sum(class2_indices), 1)]);

        % Select top CSP filters
        W_selected = W(:, [1:num_features, end-num_features+1:end]);

        % Project data using selected CSP filters
        proj_data = signal_filtered * W_selected;

        % Compute variance of CSP-projected components
        band_features = log(var(proj_data, 0, 1));

        % Concatenate features
        features = [features, band_features];
    end
end
