function result = izhikevich_simulate(p, I, duration_ms, dt_ms, v0, u0)
%IZHIKEVICH_SIMULATE Simulate the reduced Izhikevich spiking-neuron model.
% p is a struct with a,b,c,d. I is scalar or one value per sample. Time is ms;
% v uses the conventional mV numerical scale. I has model-drive units unless
% explicitly calibrated for a particular application.
if nargin < 4 || isempty(dt_ms), dt_ms = 0.25; end
if nargin < 5 || isempty(v0), v0 = -65; end
if nargin < 6 || isempty(u0), u0 = p.b * v0; end
validateattributes(duration_ms, {'numeric'}, {'scalar','positive','finite'});
validateattributes(dt_ms, {'numeric'}, {'scalar','positive','finite'});
n = ceil(duration_ms / dt_ms);
t = (0:n-1)' * dt_ms;
if isscalar(I)
    drive = repmat(I, n, 1);
else
    drive = I(:);
    if numel(drive) ~= n
        error('I must be scalar or contain one value per time sample (%d).', n);
    end
end
v = v0; u = u0; voltage = zeros(n,1); recovery = zeros(n,1);
spikeTimes = zeros(0,1);
for k = 1:n
    for half = 1:2 %#ok<NASGU> two half steps improve numerical behavior
        v = v + (dt_ms/2) * (0.04*v^2 + 5*v + 140 - u + drive(k));
    end
    u = u + dt_ms * p.a * (p.b*v - u);
    if v >= 30
        voltage(k) = 30;
        spikeTimes(end+1,1) = t(k) + dt_ms; %#ok<AGROW>
        v = p.c;
        u = u + p.d;
    else
        voltage(k) = v;
    end
    recovery(k) = u;
end
result = struct('time_ms',t,'voltage_mv',voltage,'recovery',recovery, ...
    'current',drive,'spike_times_ms',spikeTimes);
end
