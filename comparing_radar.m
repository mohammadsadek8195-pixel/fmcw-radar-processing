% 1. Load the three files into separate "structs"
mat_data = load('radar_cube_matlab.mat');
py_data  = load('radar_cube_python.mat');
cpp_data = load('radar_cube_cpp.mat');

% 2. Create your comparison figure
figure('Name', 'Radar Engine 3-Way Validation', 'Position', [100, 100, 1200, 600]);

% --- Example: Overlay the 50 Targets ---
subplot(1, 2, 1);
hold on; grid on;
title('Final 50 Targets (X/Y Coordinates)');
xlabel('Target X (m)'); ylabel('Target Y (m)');

% Plot MATLAB as thick blue circles
scatter(mat_data.TargetX, mat_data.TargetY, 100, 'bo', 'LineWidth', 2, 'DisplayName', 'MATLAB');

% Plot Python as orange X's
scatter(py_data.TargetX, py_data.TargetY, 80, 'x', 'MarkerEdgeColor', '#D95319', 'LineWidth', 2, 'DisplayName', 'Python');

% Plot C++ as red plus signs
scatter(cpp_data.TargetX, cpp_data.TargetY, 120, 'r+', 'LineWidth', 2, 'DisplayName', 'C++');

legend('show');

% --- Example: Range-Doppler Map Side-by-Side ---
subplot(1, 2, 2);
% You can use your existing MATLAB plotting functions here!
imagesc(cpp_data.radarCube_dB); 
title('C++ Range-Doppler Map');
colorbar;