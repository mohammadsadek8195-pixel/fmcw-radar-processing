import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import windows
from scipy.fft import fft, fftshift
import scipy.io

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
b_detailed_figures = True

# Use the folder where this script is located. This avoids running from the
# VS Code installation folder by mistake.
PROJECT_DIR = Path(__file__).resolve().parent

# If you keep the .mat files somewhere else, write the folder here, for example:

TARGETS_FILE = PROJECT_DIR / "radar_targets.mat"
NOISE_FILE = PROJECT_DIR / "noise_data.mat"
OUTPUT_FILE = PROJECT_DIR / "radar_cube_python.mat"

EPS = 1e-12


# ------------------------------------------------------------
# Sensor parameters
# ------------------------------------------------------------
class RadarSensor:
    def __init__(self):
        self.c0 = 299792458
        self.rg_m = 0.5
        self.B_Hz = self.c0 / (2 * self.rg_m)
        self.fc = 76.5e9
        self.lambda_val = self.c0 / self.fc  # "lambda" is reserved in Python

        self.nofSamples = 512
        self.nofChirps = 256
        self.nofRxAntennas = 16

        # This was missing in your code. It must come before self.dt.
        self.fs = 10e6
        self.dt = 1 / self.fs

        self.Ranges_m = np.arange(self.nofSamples) * self.rg_m
        self.c_sampling = "IQ"
        self.noise = 0.1 * 100

        # Calculate slope in MHz/us
        self.slope_MHz_us = (self.B_Hz / 1e6) / ((self.nofSamples - 1) * self.dt / 1e-6)

        # Chirp time rounded to 10 us
        self.chirp_time_s = np.ceil(self.nofSamples * self.dt / 10e-6) * 10e-6

        # Measurement period
        self.period_s = self.chirp_time_s * self.nofChirps

        # Doppler resolution and velocity axis
        self.doppler_res = self.lambda_val / (2 * self.period_s)
        self.Velocities_ms = (np.arange(self.nofChirps) - self.nofChirps / 2) * self.doppler_res

        # Antenna positions and azimuth axis, lambda/2 spacing
        self.antennas_pos = np.arange(self.nofRxAntennas) * (self.lambda_val / 2)
        val = (np.arange(self.nofRxAntennas) - self.nofRxAntennas / 2) / self.nofRxAntennas / 0.5
        self.Azimuths_deg = np.degrees(np.arcsin(np.clip(val, -1, 1)))

        self.static_noise = None

    @property
    def noise_shape(self):
        return (self.nofSamples, self.nofChirps, self.nofRxAntennas)


# ------------------------------------------------------------
# Coordinate conversion helpers, same convention as MATLAB
# ------------------------------------------------------------
def cart2sph(x, y, z):
    r = np.sqrt(x**2 + y**2 + z**2)
    elevation = np.arctan2(z, np.sqrt(x**2 + y**2))
    azi = np.arctan2(y, x)
    return azi, elevation, r


def sph2cart(azi, elevation, r):
    x = r * np.cos(elevation) * np.cos(azi)
    y = r * np.cos(elevation) * np.sin(azi)
    z = r * np.sin(elevation)
    return x, y, z


# ------------------------------------------------------------
# File loading helpers
# ------------------------------------------------------------
def load_targets(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {path.name}. Put it in the same folder as this script: {PROJECT_DIR}"
        )

    data = scipy.io.loadmat(path)
    if "targets" not in data:
        raise KeyError(f"{path.name} does not contain a variable named 'targets'.")

    mat = np.asarray(data["targets"], dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 4:
        raise ValueError("targets must be an Nx4 matrix: [R_m, az_deg, v_ms, rcs_dBsm].")

    return [
        {"R_m": row[0], "az_deg": row[1], "v_ms": row[2], "rcs_dBsm": row[3]}
        for row in mat
    ]


def load_or_create_noise(sensor, path):
    if path.exists():
        data = scipy.io.loadmat(path)
        if "static_noise_array" not in data:
            raise KeyError(f"{path.name} does not contain 'static_noise_array'.")
        noise = np.asarray(data["static_noise_array"])

        if noise.shape != sensor.noise_shape:
            raise ValueError(
                f"static_noise_array has shape {noise.shape}, expected {sensor.noise_shape}."
            )
        return noise.astype(np.complex128, copy=False)

    # Fallback: create the same style of fixed complex noise if noise_data.mat is missing.
    rng = np.random.default_rng(42)
    noise = sensor.noise * (
        rng.standard_normal(sensor.noise_shape) + 1j * rng.standard_normal(sensor.noise_shape)
    )
    print(f"Warning: {path.name} not found. Generated fixed random noise instead.")
    return noise


# ------------------------------------------------------------
# ADC signal generation
# ------------------------------------------------------------
def f_calcSignal(sensor, targets):
    S = sensor.nofSamples
    C = sensor.nofChirps

    # Extract target parameters into vectors, shape (T,)
    R_m = np.array([t["R_m"] for t in targets], dtype=float)
    v_ms = np.array([t["v_ms"] for t in targets], dtype=float)
    az_deg = np.array([t["az_deg"] for t in targets], dtype=float)
    amp = np.array([10 ** (t["rcs_dBsm"] / 10) for t in targets], dtype=float)

    # Beat frequency per target, shape (T,)
    tau_s = 2 * R_m / sensor.c0
    beat_freq = (tau_s / 1e-6) * sensor.slope_MHz_us * 1e6

    # Range phase, shape (S, T)
    range_phase = np.exp(
        1j
        * 2
        * np.pi
        * beat_freq[np.newaxis, :]
        * np.arange(S)[:, np.newaxis]
        * sensor.dt
    )

    # Doppler phase, shape (T, C)
    v_phase = np.exp(
        1j
        * 2
        * np.pi
        * 2
        * v_ms[:, np.newaxis]
        * np.arange(C)[np.newaxis, :]
        * sensor.chirp_time_s
        / sensor.lambda_val
    )

    # Azimuth phase, shape (T, A)
    az_phase = np.exp(
        1j
        * 2
        * np.pi
        / sensor.lambda_val
        * sensor.antennas_pos[np.newaxis, :]
        * np.sin(np.radians(az_deg))[:, np.newaxis]
    )

    # Sum all targets: result shape (samples, chirps, antennas)
    signal_adc = np.einsum(
        "st,tc,ta->sca",
        range_phase * amp[np.newaxis, :],
        v_phase,
        az_phase,
        optimize=True,
    )

    signal_adc = signal_adc + sensor.static_noise
    return signal_adc


# ------------------------------------------------------------
# Main script
# ------------------------------------------------------------
def main():
    sensor = RadarSensor()
    sensor.static_noise = load_or_create_noise(sensor, NOISE_FILE)
    targets = load_targets(TARGETS_FILE)
    print(f"Loaded {len(targets)} targets from {TARGETS_FILE.name}")

    # Scenario, sensor is at 0,0,0
    startX = 200.0
    startY = 50.0
    startZ = 0.0
    t_update = 50e-3
    start_v = 15.0
    const_a = -0.5

    x = startX
    y = startY
    z = startZ
    v_x = start_v
    v_y = 0.0
    a_x = const_a
    a_y = 0.0
    t = 0.0

    h_fig = None
    ax_tgt = None
    h_RD = None
    h_RA = None
    h_Az = None
    h_cube = None
    h_target = None

    # Variables saved after loop
    radarCube = None
    radarCube_dB = None
    peaks_2D = None
    maxRangeBin = maxDopplerBin = maxAzBin = None
    X = Y = Z = None

    while x >= 0:
        azi, elevation, r = cart2sph(x, y, z)

        if b_detailed_figures:
            r = 50
            azi = -30 / 180 * np.pi
            v_x = 5 / (0.5 * np.sqrt(3))
            v_y = 0.0
            x, y, z = sph2cart(azi, 0, r)
            print(f"x = {x:.4f}  y = {y:.4f}  z = {z:.4f}")

        # Calculate ADC signal
        signal_adc = f_calcSignal(sensor, targets)

        # Range FFT
        rangeFFT_window = windows.chebwin(sensor.nofSamples, at=100)
        rangeFFT = fft(
            signal_adc * rangeFFT_window[:, np.newaxis, np.newaxis],
            n=sensor.nofSamples,
            axis=0,
        )

        # Doppler FFT
        rangeDopplerFFT_window = windows.chebwin(sensor.nofChirps, at=100)
        rangeDopplerFFT = fftshift(
            fft(
                rangeFFT * rangeDopplerFFT_window[np.newaxis, :, np.newaxis],
                n=sensor.nofChirps,
                axis=1,
            ),
            axes=1,
        )

        # Azimuth FFT
        azimuthFFT_window = windows.chebwin(sensor.nofRxAntennas, at=30)
        radarCube = fftshift(
            fft(
                rangeDopplerFFT * azimuthFFT_window[np.newaxis, np.newaxis, :],
                n=sensor.nofRxAntennas,
                axis=2,
            ),
            axes=2,
        )
        radarCube_dB = 20 * np.log10(np.abs(radarCube) + EPS)

        # Simple CFAR-like noise floor per range gate
        Bsorted_dB = np.sort(np.max(radarCube_dB, axis=2), axis=1)
        CFAR_hist_idx = int(np.round(0.77 * Bsorted_dB.shape[1]))
        CFAR_hist_idx = np.clip(CFAR_hist_idx, 1, Bsorted_dB.shape[1])
        noise_rg_dB = Bsorted_dB[:, CFAR_hist_idx - 1]

        peaks = radarCube_dB > (noise_rg_dB[:, np.newaxis, np.newaxis] + 10)
        peaks_2D = np.any(peaks, axis=2)

        # Strongest cube cell and its slice indices
        mag_cube = np.abs(radarCube)
        indMax = np.argmax(mag_cube)
        maxCube = mag_cube.flat[indMax]
        maxRangeBin, maxDopplerBin, maxAzBin = np.unravel_index(indMax, radarCube.shape)

        # MATLAB equivalent: abs(radarCube) > maxCube/2
        X, Y, Z = np.where(mag_cube > maxCube / 2)

        # Plot
        if h_fig is None:
            h_fig = plt.figure(figsize=(16, 10))

            # Range-Doppler map at strongest azimuth bin
            ax_RD = h_fig.add_subplot(2, 3, 1)
            h_RD = ax_RD.imshow(
                20 * np.log10(np.abs(radarCube[:, :, maxAzBin]) + EPS),
                aspect="auto",
                extent=[
                    sensor.Velocities_ms[0],
                    sensor.Velocities_ms[-1],
                    sensor.Ranges_m[-1],
                    sensor.Ranges_m[0],
                ],
                vmin=50,
                vmax=130,
                origin="upper",
            )
            ax_RD.set_title("Range Doppler Map")
            ax_RD.set_xlabel("Doppler/Velocity in m/s")
            ax_RD.set_ylabel("Range in m")

            # Range-Azimuth map at strongest Doppler bin
            ax_RA = h_fig.add_subplot(2, 3, 2)
            h_RA = ax_RA.imshow(
                20 * np.log10(np.abs(radarCube[:, maxDopplerBin, :]) + EPS),
                aspect="auto",
                extent=[
                    sensor.Azimuths_deg[0],
                    sensor.Azimuths_deg[-1],
                    sensor.Ranges_m[-1],
                    sensor.Ranges_m[0],
                ],
                vmin=50,
                vmax=130,
                origin="upper",
            )
            ax_RA.set_title("Range Azimuth Map")
            ax_RA.set_xlabel("Azimuth angle in deg")
            ax_RA.set_ylabel("Range in m")

            # Target scenario
            ax_tgt = h_fig.add_subplot(2, 3, (3, 6))
            h_target = ax_tgt.quiver(y, x, -v_y, -v_x, angles="xy", scale_units="xy", scale=1)
            ax_tgt.set_xlim([-64, 64])
            ax_tgt.set_ylim([0, sensor.rg_m * sensor.nofSamples])
            ax_tgt.invert_xaxis()
            ax_tgt.set_xlabel("Target y in m")
            ax_tgt.set_ylabel("Target x in m")
            ax_tgt.set_title(f"Target: x={x:.2f}, y={y:.2f}, v_x={v_x:.2f}")
            ax_tgt.grid(True)

            # Azimuth slice at strongest range and Doppler bin
            ax_Az = h_fig.add_subplot(2, 3, 4)
            h_Az, = ax_Az.plot(
                sensor.Azimuths_deg,
                20 * np.log10(np.abs(radarCube[maxRangeBin, maxDopplerBin, :]) + EPS),
            )
            ax_Az.set_xlabel("Azimuth angle in deg")
            ax_Az.set_ylabel("Power in dB")
            ax_Az.set_ylim([80, 150])
            ax_Az.set_xlim([-90, 90])
            ax_Az.grid(True)

            # 3D radar cube scatter
            ax_3d = h_fig.add_subplot(2, 3, 5, projection="3d")
            h_cube = ax_3d.scatter(
                sensor.Ranges_m[X],
                sensor.Velocities_ms[Y],
                sensor.Azimuths_deg[Z],
                c="r",
                marker="s",
            )
            ax_3d.set_xlim([sensor.Ranges_m[0], sensor.Ranges_m[-1]])
            ax_3d.set_ylim([sensor.Velocities_ms[0], sensor.Velocities_ms[-1]])
            ax_3d.set_zlim([sensor.Azimuths_deg[0], sensor.Azimuths_deg[-1]])
            ax_3d.set_xlabel("Range in m")
            ax_3d.set_ylabel("Doppler in m/s")
            ax_3d.set_zlabel("Azimuth in deg")
            ax_3d.set_title("Radar Cube resp. Peaks")
            ax_3d.view_init(elev=40, azim=-20)

            plt.tight_layout()

        else:
            h_RD.set_data(20 * np.log10(np.abs(radarCube[:, :, maxAzBin]) + EPS))
            h_RA.set_data(20 * np.log10(np.abs(radarCube[:, maxDopplerBin, :]) + EPS))
            h_Az.set_ydata(20 * np.log10(np.abs(radarCube[maxRangeBin, maxDopplerBin, :]) + EPS))
            h_cube._offsets3d = (sensor.Ranges_m[X], sensor.Velocities_ms[Y], sensor.Azimuths_deg[Z])
            h_target.set_UVC(-v_y, -v_x)
            ax_tgt.set_title(f"Target: x={x:.2f}, y={y:.2f}, v_x={v_x:.2f}")

        plt.pause(0.01)

        if b_detailed_figures:
            break

        if (v_x <= 0) and (v_y == 0):
            break

        # Update Cartesian values
        t += t_update
        v_x += a_x * t_update
        v_y += a_y * t_update
        x -= v_x * t_update
        y -= v_y * t_update

    if radarCube is None:
        raise RuntimeError("No radar cube was generated.")

    plt.show()
    print("Finished")

    # Save maps and detected peak coordinates
    RDM_dB = 20 * np.log10(np.abs(radarCube[:, :, maxAzBin]) + EPS)
    RAM_dB = 20 * np.log10(np.abs(radarCube[:, maxDopplerBin, :]) + EPS)

    max_cube = np.max(np.abs(radarCube))
    peak_r, peak_d, peak_a = np.where(np.abs(radarCube) > max_cube / 2)

    Target_Range_m = sensor.Ranges_m[peak_r]
    Target_Velocity_ms = sensor.Velocities_ms[peak_d]
    Target_Azimuth_deg = sensor.Azimuths_deg[peak_a]

    scipy.io.savemat(
        OUTPUT_FILE,
        {
            "radarCube": radarCube,
            "radarCube_dB": radarCube_dB,
            "Ranges_m": sensor.Ranges_m,
            "Velocities_ms": sensor.Velocities_ms,
            "Azimuths_deg": sensor.Azimuths_deg,
            "maxRangeBin": maxRangeBin,
            "maxDopplerBin": maxDopplerBin,
            "maxAzBin": maxAzBin,
            "peaks_2D": peaks_2D,
            "RDM_dB": RDM_dB,
            "RAM_dB": RAM_dB,
            "Target_Range_m": Target_Range_m,
            "Target_Velocity_ms": Target_Velocity_ms,
            "Target_Azimuth_deg": Target_Azimuth_deg,
        },
    )
    print(f"Exported: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
