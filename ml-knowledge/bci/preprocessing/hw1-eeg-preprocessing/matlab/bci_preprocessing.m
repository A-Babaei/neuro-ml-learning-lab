function result = bci_preprocessing(cnt, fs, labels)
%BCI_PREPROCESSING Offline EEG filters and metadata-labeled local contrast.
% cnt is [samples x channels]. The caller must pass data already converted
% to microvolts. fs is in Hz and labels contains one electrode name per column.
arguments
    cnt (:,:) double
    fs (1,1) double {mustBePositive}
    labels
end
if numel(labels) ~= size(cnt,2)
    error('Channel labels must match the columns in cnt.');
end
bands = struct('delta',[0.5 4], 'theta',[4 8], 'alpha_mu',[8 13], ...
    'beta',[13 30], 'low_gamma',[30 45]);
result = struct;
result.fs_hz = fs;
result.bandpass_0p5_45_uv = applyBand(cnt,fs,[0.5 45],4);
bandNames = fieldnames(bands);
result.bands_uv = struct;
for k = 1:numel(bandNames)
    name = bandNames{k};
    result.bands_uv.(name) = applyBand(cnt,fs,bands.(name),4);
end
labelStrings = string(labels(:));
center = find(labelStrings == "Cz",1);
neighbors = ["C1","C2","FCz","CPz"];
[found,neighborIdx] = ismember(neighbors,labelStrings);
if ~all(found), error('Required neighbor channel(s) not found: %s',strjoin(neighbors(~found),', ')); end
if isempty(center), error('Required center channel Cz was not found.'); end
result.laplacian_uv = cnt(:,center) - mean(cnt(:,neighborIdx),2);
result.laplacian_filtered_uv = applyBand(result.laplacian_uv,fs,[0.5 40],4);
if abs(fs-round(fs)) > 1e-10
    error('This demo resamples using integer-rate p/q factors; provide integer fs for the delta resampling step.');
end
result.delta_9hz_uv = resample(result.bands_uv.delta,9,round(fs));
result.channel_labels = labelStrings;
end

function y = applyBand(x, fs, edges, order)
if ~(0 < edges(1) && edges(1) < edges(2) && edges(2) < fs/2)
    error('Band edges must satisfy 0 < low < high < Nyquist (%.3g Hz).',fs/2);
end
[z,p,k] = butter(order,edges/(fs/2),'bandpass');
[sos,g] = zp2sos(z,p,k);
y = filtfilt(sos,g,double(x));
end
