function F = fbcsp_features(X, W)
%FBCSP_FEATURES Normalized log-variance features for epoched EEG.
% X: channels x samples x trials; W: channels x spatial filters.
nTrial=size(X,3); nFilter=size(W,2); F=zeros(nTrial,nFilter);
for i=1:nTrial
    Z=W'*X(:,:,i);
    v=var(Z,0,2);
    F(i,:)=log(max(v/sum(v),eps));
end
end
