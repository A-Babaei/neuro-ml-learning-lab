function [spectrumDb, angles, eigenvalues] = music_spectrum(X,nSources,scanAngles,spacingWavelengths)
%MUSIC_SPECTRUM ULA MUSIC pseudospectrum; X is sensors-by-snapshots.
if nargin<4 || isempty(spacingWavelengths), spacingWavelengths=0.5; end
[M,N]=size(X);
if nSources<1 || nSources>=M || nSources~=floor(nSources), error('Require integer 1 <= nSources < sensors.'); end
R=(X*X')/N; R=(R+R')/2;
[V,D]=eig(R,'vector'); [eigenvalues,ix]=sort(real(D),'descend'); V=V(:,ix);
En=V(:,nSources+1:end); m=(0:M-1).'; P=zeros(size(scanAngles));
for q=1:numel(scanAngles)
    a=exp(-1i*2*pi*spacingWavelengths*m*sind(scanAngles(q)));
    P(q)=1/max(real(a'*(En*En')*a),eps);
end
spectrumDb=10*log10(P/max(P)); angles=scanAngles;
end
