function out = hh_simulate(tStop,dt,pulse,solver,p)
%HH_SIMULATE Integrate classical HH equations with a square current pulse.
% pulse fields: Start, End, Amplitude; the pulse acts on [Start,End).
% solver: 'ode15s' (default), 'ode45', or fixed-step 'rk4'.
if nargin<1 || isempty(tStop), tStop=50; end
if nargin<2 || isempty(dt), dt=0.01; end
if nargin<3 || isempty(pulse), pulse=struct('Start',10,'End',20,'Amplitude',10); end
if nargin<4 || isempty(solver), solver='ode15s'; end
if nargin<5 || isempty(p), p=hh_parameters(); end
validateattributes(tStop,{'numeric'},{'scalar','positive','finite'});
validateattributes(dt,{'numeric'},{'scalar','positive','finite'});
if ~all(isfield(pulse,{'Start','End','Amplitude'})) || pulse.Start<0 || pulse.End<pulse.Start || pulse.End>tStop
    error('pulse must contain Start, End, Amplitude with 0 <= Start <= End <= tStop.');
end
time=unique([0:dt:tStop,pulse.Start,pulse.End,tStop])';
Vrest=-65; r=hh_rates(Vrest);
m0=r.alphaM/(r.alphaM+r.betaM); h0=r.alphaH/(r.alphaH+r.betaH); n0=r.alphaN/(r.alphaN+r.betaN);
Y=zeros(numel(time),4); Y(1,:)=[Vrest,m0,h0,n0];

if strcmpi(solver,'rk4')
    for k=1:numel(time)-1
        a=time(k); b=time(k+1); step=b-a; Iapp=pulse.Amplitude*(a+b>=2*pulse.Start && a+b<2*pulse.End);
        f=@(s) hh_rhs(0,s,p,Iapp);
        k1=f(Y(k,:)'); k2=f(Y(k,:)'+step*k1/2);
        k3=f(Y(k,:)'+step*k2/2); k4=f(Y(k,:)'+step*k3);
        Y(k+1,:)=(Y(k,:)'+step*(k1+2*k2+2*k3+k4)/6)';
    end
elseif any(strcmpi(solver,{'ode15s','ode45'}))
    edges=unique([0,pulse.Start,pulse.End,tStop]);
    opts=odeset('RelTol',1e-8,'AbsTol',1e-10,'MaxStep',dt);
    for j=1:numel(edges)-1
        a=edges(j); b=edges(j+1);
        if b<=a, continue; end
        idx=find(time>a & time<=b);
        Iapp=pulse.Amplitude*((a+b)/2>=pulse.Start && (a+b)/2<pulse.End);
        [~,segment]=feval(solver,@(t,s) hh_rhs(t,s,p,Iapp),time([find(time==a,1),idx]),Y(find(time==a,1),:)');
        Y(idx,:)=segment(2:end,:) ;
    end
else
    error('solver must be ode15s, ode45, or rk4.');
end

Iapp=pulse.Amplitude*(time>=pulse.Start & time<pulse.End);
INa=p.gNa.*Y(:,2).^3.*Y(:,3).*(Y(:,1)-p.ENa);
IK=p.gK.*Y(:,4).^4.*(Y(:,1)-p.EK);
IL=p.gL.*(Y(:,1)-p.EL);
out=struct('time',time,'state',Y,'stimulus',Iapp,'INa',INa,'IK',IK,'IL',IL,'parameters',p,'solver',solver);
end
