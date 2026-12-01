function dState = hh_rhs(~,state,p,Iapp)
%HH_RHS Derivative of state [V;m;h;n] for injected current density Iapp.
V=state(1); m=state(2); h=state(3); n=state(4);
r=hh_rates(V);
INa=p.gNa*m^3*h*(V-p.ENa);
IK=p.gK*n^4*(V-p.EK);
IL=p.gL*(V-p.EL);
dV=(Iapp-INa-IK-IL)/p.Cm;
dm=r.alphaM*(1-m)-r.betaM*m;
dh=r.alphaH*(1-h)-r.betaH*h;
dn=r.alphaN*(1-n)-r.betaN*n;
dState=[dV;dm;dh;dn];
end
