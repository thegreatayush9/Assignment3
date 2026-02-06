%% Problem 1A: CSTR Dynamics - RK4 vs ode45 Comparison
% Simulates CSTR with 3 steady states, perturbations, and compares RK4 with ode45
clear; clc; close all;

%% --- Model Parameters ---
F = 1.0;           % m^3/h
V = 1.0;           % m^3
Caf = 10.0;        % kgmol/m^3
Tf = 298.0;        % K
k0 = 36e6;         % h^-1
E = 12000.0;       % kcal/kgmol
R = 1.987;         % kcal/(kgmol K)
dH = -6500.0;      % kcal/kgmol
rho_Cp = 500.0;    % kcal/(m^3 K)
UA = 150.0;        % kcal/(K h)
Vj = 0.25;         % m^3
Fj = 1.25;         % m^3/h
Tj0 = 298.0;       % K
rhoj_Cj = 600.0;   % kcal/(m^3 K)

%% --- Steady States (from Assignment 2) ---
steady_states = [
    8.9686, 308.73, 299.79;   % Low Conversion (Stable)
    6.1650, 337.88, 304.65;   % Intermediate (Unstable)
    1.4094, 387.34, 312.89    % High Conversion (Stable)
];
ss_names = {'Low Conversion (Stable)', 'Intermediate (Unstable)', 'High Conversion (Stable)'};
perturbations = [1, 5, 25];   % Percentage perturbations

%% --- Simulation Parameters ---
t_start = 0;
t_end = 50;        % hours
h_values = [0.1, 0.01, 0.001];  % Different step sizes for RK4

%% --- Part 1: Simulate each steady state with perturbations ---
for ss_idx = 1:3
    figure('Name', sprintf('Steady State %d: %s', ss_idx, ss_names{ss_idx}), ...
           'Position', [100 100 1200 800]);
    sgtitle(sprintf('CSTR Dynamics: %s', ss_names{ss_idx}), 'FontSize', 14);
    
    for p_idx = 1:3
        p = perturbations(p_idx);
        y0 = steady_states(ss_idx, :) * (1 + p/100);
        
        % Solve with ode45 (reference solution)
        [t_ode45, y_ode45] = ode45(@cstr_ode, [t_start, t_end], y0);
        
        % Solve with RK4 (h = 0.01)
        h = 0.01;
        [t_rk4, y_rk4] = solve_rk4(@cstr_ode, [t_start t_end], y0, h);
        
        % Plot Ca
        subplot(3, 3, 1 + (p_idx-1)*3);
        plot(t_ode45, y_ode45(:,1), 'b-', 'LineWidth', 1.5); hold on;
        plot(t_rk4, y_rk4(:,1), 'r--', 'LineWidth', 1);
        yline(steady_states(ss_idx, 1), 'k:', 'LineWidth', 1);
        title(sprintf('+%d%% Perturbation: C_A', p));
        xlabel('Time (h)'); ylabel('C_A (kgmol/m^3)');
        legend('ode45', 'RK4', 'SS', 'Location', 'best');
        grid on;
        
        % Plot T
        subplot(3, 3, 2 + (p_idx-1)*3);
        plot(t_ode45, y_ode45(:,2), 'b-', 'LineWidth', 1.5); hold on;
        plot(t_rk4, y_rk4(:,2), 'r--', 'LineWidth', 1);
        yline(steady_states(ss_idx, 2), 'k:', 'LineWidth', 1);
        title(sprintf('+%d%% Perturbation: T', p));
        xlabel('Time (h)'); ylabel('T (K)');
        legend('ode45', 'RK4', 'SS', 'Location', 'best');
        grid on;
        
        % Plot Tj
        subplot(3, 3, 3 + (p_idx-1)*3);
        plot(t_ode45, y_ode45(:,3), 'b-', 'LineWidth', 1.5); hold on;
        plot(t_rk4, y_rk4(:,3), 'r--', 'LineWidth', 1);
        yline(steady_states(ss_idx, 3), 'k:', 'LineWidth', 1);
        title(sprintf('+%d%% Perturbation: T_j', p));
        xlabel('Time (h)'); ylabel('T_j (K)');
        legend('ode45', 'RK4', 'SS', 'Location', 'best');
        grid on;
    end
end

%% --- Part 2: Step Size Analysis for RK4 ---
figure('Name', 'Step Size Analysis', 'Position', [100 100 1000 600]);
sgtitle('Effect of RK4 Step Size on Accuracy', 'FontSize', 14);

% Use intermediate steady state with 5% perturbation (most dynamic)
y0 = steady_states(2, :) * 1.05;

% Reference: ode45 with tight tolerances
opts = odeset('RelTol', 1e-10, 'AbsTol', 1e-12);
[t_ref, y_ref] = ode45(@cstr_ode, [t_start, t_end], y0, opts);

colors = {'r', 'g', 'b'};
errors = zeros(3, 1);

subplot(2, 2, 1);
plot(t_ref, y_ref(:,2), 'k-', 'LineWidth', 2); hold on;
title('Temperature Comparison');
xlabel('Time (h)'); ylabel('T (K)');

for i = 1:length(h_values)
    h = h_values(i);
    [t_rk4, y_rk4] = solve_rk4(@cstr_ode, [t_start t_end], y0, h);
    
    plot(t_rk4, y_rk4(:,2), colors{i}, 'LineWidth', 1);
    
    % Calculate error at final time
    T_ref_end = interp1(t_ref, y_ref(:,2), t_end);
    errors(i) = abs(y_rk4(end, 2) - T_ref_end);
end
legend('Reference', 'h=0.1', 'h=0.01', 'h=0.001', 'Location', 'best');
grid on;

% Error vs Step Size plot
subplot(2, 2, 2);
loglog(h_values, errors, 'bo-', 'LineWidth', 2, 'MarkerSize', 10);
hold on;
% Expected 4th order convergence line
loglog(h_values, errors(1) * (h_values / h_values(1)).^4, 'r--', 'LineWidth', 1.5);
title('Error vs Step Size');
xlabel('Step Size h'); ylabel('Error in T(t_{end})');
legend('Actual Error', 'O(h^4) reference', 'Location', 'best');
grid on;

% Print summary
subplot(2, 2, [3 4]);
axis off;
text(0.1, 0.9, 'Step Size Analysis Summary:', 'FontSize', 12, 'FontWeight', 'bold');
text(0.1, 0.7, sprintf('h = 0.1:   Error = %.6f K', errors(1)), 'FontSize', 11);
text(0.1, 0.55, sprintf('h = 0.01:  Error = %.6f K', errors(2)), 'FontSize', 11);
text(0.1, 0.4, sprintf('h = 0.001: Error = %.6f K', errors(3)), 'FontSize', 11);
text(0.1, 0.2, 'RK4 shows 4th-order convergence: Error ∝ h^4', 'FontSize', 11, 'FontStyle', 'italic');

fprintf('\n=== Step Size Analysis ===\n');
fprintf('h = 0.1:   Error = %.6e K\n', errors(1));
fprintf('h = 0.01:  Error = %.6e K\n', errors(2));
fprintf('h = 0.001: Error = %.6e K\n', errors(3));

%% --- ODE Function ---
function dydt = cstr_ode(~, y)
    % Parameters (redefined inside for ode45 compatibility)
    F = 1.0; V = 1.0; Caf = 10.0; Tf = 298.0;
    k0 = 36e6; E = 12000.0; R = 1.987;
    dH = -6500.0; rho_Cp = 500.0; UA = 150.0;
    Vj = 0.25; Fj = 1.25; Tj0 = 298.0; rhoj_Cj = 600.0;
    
    Ca = y(1); T = y(2); Tj = y(3);
    
    % Rate of reaction (Arrhenius)
    r = k0 * exp(-E / (R * T)) * Ca;
    
    % ODEs
    dCa_dt = (F/V)*(Caf - Ca) - r;
    dT_dt = (F/V)*(Tf - T) + ((-dH)/rho_Cp)*r - (UA/(rho_Cp*V))*(T - Tj);
    dTj_dt = (Fj/Vj)*(Tj0 - Tj) + (UA/(rhoj_Cj*Vj))*(T - Tj);
    
    dydt = [dCa_dt; dT_dt; dTj_dt];
end

%% --- RK4 Solver ---
function [t, y] = solve_rk4(odefun, tspan, y0, h)
    t = (tspan(1):h:tspan(2))';
    n = length(t);
    y = zeros(n, length(y0));
    y(1, :) = y0;
    
    for i = 1:(n-1)
        ti = t(i);
        yi = y(i, :)';
        
        k1 = odefun(ti, yi);
        k2 = odefun(ti + h/2, yi + h*k1/2);
        k3 = odefun(ti + h/2, yi + h*k2/2);
        k4 = odefun(ti + h, yi + h*k3);
        
        y(i+1, :) = (yi + (h/6)*(k1 + 2*k2 + 2*k3 + k4))';
    end
end
