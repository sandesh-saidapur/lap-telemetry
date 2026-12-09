% Check the MATLAB lap-sim port against the Python reference outputs.
% Run from the matlab/ folder after:  .venv/bin/python scripts/export_lapsim_reference.py
%
% Passes if the lap time agrees with Python to within expected.tolerance_s and
% the sampled speed profile agrees to within 1e-6 m/s.

here = fileparts(mfilename('fullpath'));
curv = load(fullfile(here, 'reference', 'curvature.csv'));  % plain numeric file; works in MATLAB and Octave
expected = jsondecode(fileread(fullfile(here, 'reference', 'expected.json')));

theta = expected.theta(:)';
[t, v] = lapsim_lap_time(curv(:), expected.ds_m, theta);

tol_t = expected.tolerance_s;
dt_lap = abs(t - expected.lap_time_s);
v_ref = expected.speed_ms_every_100(:);
v_mat = v(1:20:end);
n = min(numel(v_ref), numel(v_mat));
dv = max(abs(v_mat(1:n) - v_ref(1:n)));

fprintf('MATLAB lap time %.6f s, Python %.6f s, |diff| %.2e s (tol %.0e)\n', ...
    t, expected.lap_time_s, dt_lap, tol_t);
fprintf('Max speed-profile difference %.2e m/s (tol 1e-6)\n', dv);

if dt_lap <= tol_t && dv <= 1e-6
    disp('PASS: MATLAB port matches Python within tolerance.');
else
    error('FAIL: MATLAB port differs from Python beyond tolerance.');
end
