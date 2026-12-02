import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

# 1. Teleport to your folder
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)

# Physical Limits
extent_rdm = [-15, 15, 0, 50]
extent_ram = [-60, 60, 0, 50]

platforms = [
    ('MATLAB', 'radar_cube_matlab.mat'),
    ('Python', 'radar_cube_python.mat'),
    ('C++', 'radar_cube_cpp.mat')
]

# Load target ground truth
try:
    targets_data = sio.loadmat('radar_targets.mat')['targets']
except Exception:
    targets_data = []

# 2. Create the massive single window
fig = plt.figure(figsize=(22, 12))
fig.canvas.manager.set_window_title('1-Window Ultimate Comparison (Final Snapshot)')

for i, (name, filename) in enumerate(platforms):
    if not os.path.exists(filename):
        print(f"Skipping {name}: file not found.")
        continue
    
    # Load data
    data = sio.loadmat(filename)
    cube = data.get('radarCube', data.get('radar_cube', data.get('cube')))
    
    # Find Peaks
    idx_max = np.argmax(np.abs(cube))
    r_max, d_max, az_max = np.unravel_index(idx_max, cube.shape)
    
    # Calculate Maps
    rdm = 20 * np.log10(np.abs(cube[:, :, az_max]) + 1e-10)
    ram = 20 * np.log10(np.abs(cube[:, d_max, :]) + 1e-10)
    az_cut = 20 * np.log10(np.abs(cube[r_max, d_max, :]) + 1e-10)
    
    Ranges = np.linspace(0, 50, cube.shape[0])
    Vels = np.linspace(-15, 15, cube.shape[1])
    Azims = np.linspace(-60, 60, cube.shape[2])

    # Col 1: Range-Doppler Map
    ax1 = plt.subplot(3, 5, i*5 + 1)
    ax1.imshow(rdm, aspect='auto', cmap='jet', origin='lower', extent=extent_rdm)
    ax1.set_title(f'{name}: RDM', fontweight='bold')
    ax1.set_ylabel('Range (m)')
    if i == 2: ax1.set_xlabel('Velocity (m/s)')

    # Col 2: Range-Azimuth Map
    ax2 = plt.subplot(3, 5, i*5 + 2)
    ax2.imshow(ram, aspect='auto', cmap='jet', origin='lower', extent=extent_ram)
    ax2.set_title(f'{name}: RAM', fontweight='bold')
    if i == 2: ax2.set_xlabel('Azimuth (deg)')

    # Col 3: 1D Azimuth Cut (Bottom-Left from your screenshot)
    ax3 = plt.subplot(3, 5, i*5 + 3)
    ax3.plot(Azims, az_cut, color='blue', linewidth=2)
    ax3.scatter(Azims[az_max], az_cut[az_max], color='red', s=50, zorder=5) # Mark the peak
    ax3.set_title(f'{name}: 1D Azimuth Cut', fontweight='bold')
    ax3.grid(True)
    if i == 2: ax3.set_xlabel('Azimuth (deg)')

    # Col 4: 3D Peak Scatter (Bottom-Mid from your screenshot)
    ax4 = fig.add_subplot(3, 5, i*5 + 4, projection='3d')
    ax4.scatter(Ranges[r_max], Vels[d_max], Azims[az_max], color='red', s=100)
    ax4.set_title(f'{name}: 3D Peak', fontweight='bold')
    ax4.set_xlim(0, 50); ax4.set_ylim(-15, 15); ax4.set_zlim(-60, 60)

    # Col 5: Target Scenario Quiver (Top-Right from your screenshot)
    ax5 = plt.subplot(3, 5, i*5 + 5)
    ax5.set_title(f'{name}: Target Scenario', fontweight='bold')
    ax5.set_xlim(-50, 50); ax5.set_ylim(0, 50)
    ax5.grid(True)
    for row in targets_data:
        R, az, v, _ = row
        az_rad = np.deg2rad(az)
        x, y = R * np.cos(az_rad), R * np.sin(az_rad)
        vx, vy = v * np.cos(az_rad), v * np.sin(az_rad)
        ax5.quiver(y, x, -vy, -vx, color='red', scale=50)
        ax5.scatter(y, x, color='blue')
    if i == 2: ax5.set_xlabel('Target y (m)')

plt.tight_layout()
plt.show()
