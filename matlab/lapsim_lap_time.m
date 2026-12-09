function [t, v] = lapsim_lap_time(curv, ds, theta)
%LAPSIM_LAP_TIME  Point-mass lap time on a closed track (MATLAB port).
%   [t, v] = lapsim_lap_time(curv, ds, theta)
%
%   curv   curvature samples (1/m), one lap, uniform spacing ds (m)
%   theta  [mu, P_kw, CdA, ClA]
%
%   Port of src/lapdyn/lapsim.py: same constants, same two-pass method,
%   two laps simulated so the start/finish speed is steady state, and
%   only the second lap timed. Check outputs with check_against_python.m.

G = 9.80665;
RHO = 1.2;
CRR = 0.015;
ETA = 0.9;
MASS = 798.0;
V_CAP = 110.0;

mu = theta(1);
P_w = theta(2) * 1000.0;
CdA = theta(3);
ClA = theta(4);

nLap = numel(curv);
k = max(abs([curv(:); curv(:)]), 1e-6);
n = numel(k);

% Corner speed limit with downforce (closed form).
denom = 1.0 - mu * RHO * ClA ./ (2.0 * MASS * k);
vc = V_CAP * ones(n, 1);
ok = denom > 0;
vc(ok) = sqrt(mu * G ./ (k(ok) .* denom(ok)));
vc = min(vc, V_CAP);
vc = min(vc, top_speed_cap(P_w, CdA));

vf = zeros(n, 1);
vb = zeros(n, 1);
vf(1) = vc(1);
vb(n) = vc(n);

% Forward pass (acceleration).
for i = 1:n-1
    v = max(vf(i), 1.0);
    down = 0.5 * RHO * ClA * v * v / MASS;
    aGrip = mu * (G + down);
    aLat = v * v * k(i);
    aLongAvail = sqrt(max(aGrip * aGrip - aLat * aLat, 0.0));
    aEngine = ETA * P_w / (MASS * v);
    drag = 0.5 * RHO * CdA * v * v / MASS + CRR * G;
    a = min(aLongAvail, aEngine) - drag;
    vNextSq = vf(i)^2 + 2.0 * a * ds;
    vf(i+1) = min(sqrt(max(vNextSq, 0.0)), vc(i+1));
end

% Backward pass (braking).
for i = n:-1:2
    v = max(vb(i), 1.0);
    down = 0.5 * RHO * ClA * v * v / MASS;
    aGrip = mu * (G + down);
    aLat = v * v * k(i);
    aLongAvail = sqrt(max(aGrip * aGrip - aLat * aLat, 0.0));
    drag = 0.5 * RHO * CdA * v * v / MASS + CRR * G;
    aDec = aLongAvail + drag;
    vPrevSq = vb(i)^2 + 2.0 * aDec * ds;
    vb(i-1) = min(sqrt(max(vPrevSq, 0.0)), vc(i-1));
end

v = min(min(vf, vb), vc);
v = max(v, 1.0);
dt = 2.0 * ds ./ (v(1:end-1) + v(2:end));
t = sum(dt(nLap+1:end));          % time of the second lap only
v = v(nLap+1:2*nLap);             % speed profile of the second lap
end

function vmax = top_speed_cap(P_w, CdA)
% Speed where engine power equals drag plus rolling resistance (bisection).
G = 9.80665; RHO = 1.2; CRR = 0.015; ETA = 0.9; MASS = 798.0; V_CAP = 110.0;
lo = 1.0;
hi = V_CAP;
for it = 1:60
    mid = 0.5 * (lo + hi);
    surplus = ETA * P_w - (0.5 * RHO * CdA * mid^3 + CRR * MASS * G * mid);
    if surplus > 0
        lo = mid;
    else
        hi = mid;
    end
end
vmax = lo;
end
