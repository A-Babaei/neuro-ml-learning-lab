function rates = hh_rates(V)
%HH_RATES Canonical Hodgkin-Huxley gate rates for absolute voltage in mV.
% Returned rates have units ms^-1. vtrap handles removable 0/0 singularities.
rates.alphaM=0.1*vtrap(V+40,10);
rates.betaM=4*exp(-(V+65)/18);
rates.alphaH=0.07*exp(-(V+65)/20);
rates.betaH=1/(1+exp(-(V+35)/10));
rates.alphaN=0.01*vtrap(V+55,10);
rates.betaN=0.125*exp(-(V+65)/80);
end

function value=vtrap(x,scale)
if abs(x)<1e-7
    value=scale*(1+x/(2*scale));
else
    value=x/(-expm1(-x/scale));
end
end
