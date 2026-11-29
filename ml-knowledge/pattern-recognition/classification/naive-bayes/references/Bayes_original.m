% A.Babaei
% Time 12:05 , Date 16/8/2024
clc; clear; close all;

%% Power Density Function
function [group] = myBayesClassifier(data,muP,sigmaP,pw)
%UNTITLED2 Summary of this function goes here
%   Detailed explanation goes here
for i=1:size(data,2)
    xi= data(:,i);
    for j= 1:size(muP,2)
        L(j) =  mypdf(xi,muP(:,j),sigmaP(:,:,j));
        ps(j) = L(j) * pw(j);
    end
    [~,group(i)] = max(ps);
end

end


