%% HW3 corrected BCI IV Dataset 1b pipeline
% Requires Signal Processing and Statistics and Machine Learning Toolboxes.
% Epoch, label, and preprocessing decisions are explicit. Each CV fold fits
% its scaler/classifier and CSP spatial filters using training trials only.
clear; close all; clc;
dataFile=getenv('BCI_DATASET');
if isempty(dataFile), dataFile='BCICIV_calib_ds1b_100Hz.mat'; end
D=load(dataFile,'cnt','mrk','nfo');
raw=0.1*double(D.cnt); fs=double(D.nfo.fs); % microvolts
labels=cellstr(string(D.nfo.clab(:)));
markerPos=double(D.mrk.pos(:)); y=double(D.mrk.y(:)); % +1/-1
channelNames={'C5','C3','C1','Cz','C2','C4','C6'};
ch=cellfun(@(s)find(strcmpi(labels,s),1),channelNames);
assert(all(ch>0),'A requested central channel was not found.');
channelNames=labels(ch);
epochN=round(4*fs); X=zeros(numel(ch),epochN,numel(y));
keep=true(numel(y),1);
for i=1:numel(y)
    a=markerPos(i); b=a+epochN-1; % MAT marker positions are 1-based
    if a<1 || b>size(raw,1), keep(i)=false; continue; end
    Xi=raw(a:b,ch)';
    [b,a]=butter(4,[0.5 30]/(fs/2),'bandpass');
    Xi=filtfilt(b,a,Xi')'; % zero-phase within this epoch (offline)
    Xi=Xi-mean(Xi,1);        % instantaneous CAR across selected channels
    X(:,:,i)=Xi;
end
X=X(:,:,keep); y=y(keep);

%% Hand-crafted features: variance, kurtosis and log band power per channel
bands=[0.5 4;4 8;8 12;12 30]; nT=numel(y); nC=size(X,1);
statFeat=zeros(nT,2*nC); bandFeat=zeros(nT,4*nC);
for i=1:nT
    for c=1:nC
        v=X(c,:,i);
        statFeat(i,c)=log(max(var(v,0,2),eps));
        statFeat(i,nC+c)=kurtosis(v,0,2)-3; % Fisher/excess convention
        for b=1:4
            bp=bandpower(v,fs,bands(b,:));
            bandFeat(i,(b-1)*nC+c)=log(max(bp,eps));
        end
    end
end
featureSets={statFeat,bandFeat,[statFeat bandFeat]};
featureNames={'Variance + kurtosis','Band power','All hand-crafted'};

%% Stratified 5-fold CV. All data-dependent transforms stay in each fold.
rng(42); foldID=crossvalind('Kfold',categorical(y),5);
results=struct(); oof=cell(numel(featureSets),2); accByFold=zeros(5,numel(featureSets),2);
for f=1:numel(featureSets)
  for m=1:2
    pred=zeros(nT,1); truth=y;
    for k=1:5
      te=foldID==k; tr=~te; F=featureSets{f};
      if m==1
        mdl=fitcsvm(F(tr,:),y(tr),'KernelFunction','rbf','KernelScale','auto','Standardize',true);
      else
        mdl=fitcknn(F(tr,:),y(tr),'NumNeighbors',5,'Distance','euclidean','Standardize',true);
      end
      pred(te)=predict(mdl,F(te,:));
      accByFold(k,f,m)=mean(pred(te)==y(te));
    end
    oof{f,m}=pred;
  end
end
disp('Feature set | classifier | mean fold accuracy (%)');
for f=1:3, for m=1:2
    fprintf('%s | %s | %.2f +/- %.2f\n',featureNames{f}, ...
      choose(m==1,'SVM','KNN'),100*mean(accByFold(:,f,m)),100*std(accByFold(:,f,m)));
end,end

%% CSP / FBCSP evaluation with fold-specific spatial filters
% This section compares fixed-band CSP features with fixed SVM and KNN.
bank=[0.5 4;4 8;8 12;12 30]; spatial={'CSP','FBCSP'};
spatialAcc=zeros(5,2,2);
for s=1:2
  if s==1, bandList=[8 30]; else, bandList=bank; end
  for k=1:5
    te=foldID==k; tr=~te; Ftr=[]; Fte=[];
    for b=1:size(bandList,1)
      [bf,af]=butter(4,bandList(b,:)/(fs/2),'bandpass');
      Xb=zeros(size(X));
      for i=1:nT, Xb(:,:,i)=filtfilt(bf,af,squeeze(X(:,:,i))')'; end
      W=csp_trials(Xb(:,:,tr),y(tr),2,1e-3);
      Ftr=[Ftr fbcsp_features(Xb(:,:,tr),W)];
      Fte=[Fte fbcsp_features(Xb(:,:,te),W)];
    end
    for m=1:2
      if m==1, mdl=fitcsvm(Ftr,y(tr),'KernelFunction','rbf','KernelScale','auto','Standardize',true);
      else, mdl=fitcknn(Ftr,y(tr),'NumNeighbors',5,'Standardize',true); end
      p=predict(mdl,Fte); spatialAcc(k,s,m)=mean(p==y(te));
    end
  end
end
fprintf('\nCSP/FBCSP results (mean +/- fold SD, percent):\n');
for s=1:2, for m=1:2
    fprintf('%s + %s: %.2f +/- %.2f\n',spatial{s},choose(m==1,'SVM','KNN'), ...
       100*mean(spatialAcc(:,s,m)),100*std(spatialAcc(:,s,m)));
end,end

% Small helper for inline display strings.
function out=choose(cond,a,b), if cond, out=a; else, out=b; end, end
