% A.Babaei
% Time 10:45 , Date 16/8/2024
clc; clear; close all;
%% MUSIC Algot
% Parameters
num_sensors = 6; % Number of sensors
num_signals = 3; % Number of signals
angles = [-30, 10, 50]; % True angles of arrival (DOA)
theta_range = -90:0.1:90; % Scanning range for DOA

% Generate synthetic data for the covariance matrix
% Assume narrowband sources with random phases and Gaussian noise
S = exp(1j * 2 * pi * rand(num_signals, 1000)); % Random signal matrix (num_signals x num_samples)
A = steering_matrix(num_sensors, angles); % Steering matrix (num_sensors x num_signals)
X = A * S + 0.1 * (randn(num_sensors, 1000) + 1j * randn(num_sensors, 1000)); % Received signals
Rx = (X * X') / size(X, 2); % Covariance matrix

% Run MUSIC algorithm to estimate the spectrum
[P_music, theta_scan] = music_spectrum(Rx, num_signals, num_sensors, theta_range);

% Plot the result
figure('Name','MUSIC');
plot(theta_scan, P_music, 'LineWidth', 3.14);
xlabel('Angle (degrees)', 'FontSize', 18);
ylabel('Normalized Power Spectrum (dB)', 'FontSize', 18);
title('MUSIC Spectrum', 'FontSize', 20);
set(gca, 'FontSize', 18); grid on;

% Helper function to compute steering matrix for multiple angles
function A = steering_matrix(num_sensors, angles)
    A = zeros(num_sensors, length(angles));
    for i = 1:length(angles)
        A(:, i) = steering_vector(num_sensors, angles(i));
    end
end

% MUSIC algorithm function
function [P_music, theta_scan] = music_spectrum(Rx, num_signals, num_sensors, theta_range)
    % Ensure theta_scan is assigned correctly
    theta_scan = theta_range;
    
    % Eigenvalue Decomposition
    [U, D] = eig(Rx);
    [~, idx] = sort(diag(D), 'descend');
    U = U(:, idx);

    % Signal and noise subspace
    Us = U(:, 1:num_signals);    % Signal subspace
    Un = U(:, num_signals+1:end); % Noise subspace

    % Scan over the angle range
    P_music = zeros(size(theta_range));
    for i = 1:length(theta_range)
        theta = theta_range(i);
        a_theta = steering_vector(num_sensors, theta);
        P_music(i) = 1 / abs(a_theta' * (Un * Un') * a_theta);
    end

    % Normalize the MUSIC spectrum
    P_music = 10*log10(P_music / max(P_music));
end

% Steering vector function
function a_theta = steering_vector(num_sensors, theta)
    d = 0.5; % Normalized element spacing (in terms of wavelength)
    k = -pi * sin(deg2rad(theta)); % Wavenumber
    a_theta = exp(1j * k * (0:num_sensors-1) * d).';
end



