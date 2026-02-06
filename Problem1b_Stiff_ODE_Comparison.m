%% Problem 1B: Stiff Differential Equations Comparison
% Comparing ode45 (explicit) vs ode15s (stiff solver)
clear; clc; close all;

% Initial conditions and time span
y0 = [52.29; 83.82]; % Initial values
tspan = [0 10];      % Time span

% --- 1. Solve using ode45 (Explicit Runge-Kutta) ---
tic;
[t45, y45] = ode45(@stiff_system, tspan, y0);
time45 = toc;
steps45 = length(t45);

% --- 2. Solve using ode15s (Stiff Solver) ---
tic;
[t15, y15] = ode15s(@stiff_system, tspan, y0);
time15 = toc;
steps15 = length(t15);

% --- 3. Visualization ---
figure('Name', 'Stiff ODE Comparison', 'NumberTitle', 'off');

subplot(2,1,1);
plot(t45, y45(:,1), 'r-', 'LineWidth', 1.5); hold on;
plot(t15, y15(:,1), 'b--', 'LineWidth', 1.5);
title('Comparison of y_1(t)');
ylabel('y_1');
legend('ode45', 'ode15s');
grid on;

subplot(2,1,2);
plot(t45, y45(:,2), 'r-', 'LineWidth', 1.5); hold on;
plot(t15, y15(:,2), 'b--', 'LineWidth', 1.5);
title('Comparison of y_2(t)');
ylabel('y_2');
xlabel('Time (t)');
legend('ode45', 'ode15s');
grid on;

% --- 4. Efficiency Report ---
fprintf('\n========================================\n');
fprintf('    Stiff ODE Solver Comparison\n');
fprintf('========================================\n');
fprintf('Solver     | Steps  | Time (sec)\n');
fprintf('-----------|--------|------------\n');
fprintf('ode45      | %5d  | %.6f\n', steps45, time45);
fprintf('ode15s     | %5d  | %.6f\n', steps15, time15);
fprintf('========================================\n');

if steps45 > steps15
    fprintf('ode15s used %.1fx fewer steps (more efficient for stiff ODEs)\n', steps45/steps15);
end

%% --- Derivative Function ---
% This is a stiff system due to the large difference in eigenvalues
function dydt = stiff_system(~, y)
    y1 = y(1);
    y2 = y(2);
    
    % dy1/dt = -5*y1 + 3*y2
    % dy2/dt = 100*y1 - 301*y2
    % Eigenvalues: -6 and -300 (ratio of 50:1 makes it stiff)
    
    dy1dt = -5*y1 + 3*y2;
    dy2dt = 100*y1 - 301*y2;
    
    dydt = [dy1dt; dy2dt];
end