function W = csp_trials(X, y, nPairs, reg)
%CSP_TRIALS Fit regularized binary CSP on training epochs only.
% X: channels x samples x trials; y: one label per trial (+1/-1).
% W: channels x (2*nPairs) spatial-filter matrix.
arguments
    X (:,:,:) double
    y (:,1) double
    nPairs (1,1) double {mustBeInteger,mustBePositive} = 2
    reg (1,1) double {mustBeGreaterThanOrEqual(reg,0),mustBeLessThan(reg,1)} = 1e-3
end
classes = unique(y);
assert(numel(classes)==2,'CSP is implemented here for exactly two classes.');
C = size(X,1); covClass = zeros(C,C,2);
for k=1:2
    trials = find(y==classes(k));
    for ii=trials(:)'
        Xi = X(:,:,ii) - mean(X(:,:,ii),2);
        Ci = Xi*Xi';
        Ci = Ci / max(trace(Ci),eps);
        covClass(:,:,k) = covClass(:,:,k) + Ci/numel(trials);
    end
    covClass(:,:,k) = (1-reg)*covClass(:,:,k) + ...
        reg*trace(covClass(:,:,k))/C*eye(C);
end
[V,D] = eig(covClass(:,:,1), covClass(:,:,1)+covClass(:,:,2));
[~,order] = sort(diag(D),'ascend');
if 2*nPairs > C, error('nPairs must not exceed floor(nChannels/2).'); end
pick = [order(1:nPairs); order(end-nPairs+1:end)];
W = V(:,pick);
end
