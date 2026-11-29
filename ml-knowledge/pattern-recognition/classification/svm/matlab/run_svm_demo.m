% Compare a library RBF SVM and a from-scratch linear SVM.
rng(7); X = randn(240,2); y = ones(240,1);
y(X(:,1)+0.5*X(:,2)<0) = -1;
perm = randperm(size(X,1)); X=X(perm,:); y=y(perm);
nTrain = round(0.75*size(X,1)); Xtr=X(1:nTrain,:); ytr=y(1:nTrain);
Xte=X(nTrain+1:end,:); yte=y(nTrain+1:end);
mdl = svm_library(Xtr,ytr,'rbf',1,'auto',true);
[yRbf,~] = predict(mdl,Xte);
linear = linear_svm_from_scratch(Xtr,ytr,1,0.01,2000,42);
[yLinear,~] = svm_predict(linear,Xte);
fprintf('RBF SVM accuracy: %.3f\n',mean(yRbf==yte));
fprintf('Scratch linear accuracy: %.3f\n',mean(yLinear==yte));
figure; gscatter(Xte(:,1),Xte(:,2),yte); title('SVM held-out example');
xlabel('Feature 1'); ylabel('Feature 2'); grid on;

