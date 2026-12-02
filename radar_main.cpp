#include "radar_defs.h"
#include "fft_cheb.h"
#include "mat_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

// =============================================================================
// f_calcSignal — mirrors MATLAB function f_calcSignal(sensor, target)
// Builds the 3-D ADC signal by summing contributions from all targets,
// then adds the pre-loaded noise array (loaded from noise_data.mat).
// =============================================================================
static Array3D f_calcSignal(const Sensor& sensor,
                            const std::vector<Target>& targets)
{
    int S = sensor.nofSamples;
    int C = sensor.nofChirps;
    int A = sensor.nofRxAntennas;

    Array3D signal(S, C, A);   // complex zeros (S × C × A)

    for (const auto& tgt : targets) {
        // Amplitude:  A = 10^(rcs_dBsm / 10)
        double Amp = std::pow(10.0, tgt.rcs_dBsm / 10.0);

        // Target range in time: tau_s = 2*R/c0
        double tau_s = 2.0 * tgt.R_m / sensor.c0;

        // Beat frequency: f_beat = (tau_s/1us) * slope_MHz_us * 1e6
        double beat_freq = (tau_s / 1e-6) * sensor.slope_MHz_us * 1e6;

        // Range phase vector (S,): exp(j*2*pi*beat_freq * s * dt)
        // Mirrors MATLAB: A*exp(2i*pi*beat_freq.*(0:S-1).'*dt)
        std::vector<cxd> range_phase(S);
        for (int s = 0; s < S; ++s) {
            double phi = 2.0 * PI * beat_freq * s * sensor.dt;
            range_phase[s] = Amp * cxd(std::cos(phi), std::sin(phi));
        }

        // Velocity phase vector (C,): exp(j * c * 2*pi*2*v*chirp_time/lambda)
        // Mirrors MATLAB: exp(1i*velocity_phase) where
        //   velocity_phase = (0:C-1)*2*pi*2*v*chirp_time/lambda
        std::vector<cxd> vel_phase(C);
        for (int c = 0; c < C; ++c) {
            double phi = c * 2.0 * PI * 2.0 * tgt.v_ms
                         * sensor.chirp_time_s / sensor.lambda_val;
            vel_phase[c] = cxd(std::cos(phi), std::sin(phi));
        }

        // Azimuth phase vector (A,): exp(j * 2*pi/lambda * ant_pos * sin(az))
        // Mirrors MATLAB: exp(1i*2*pi/lambda*antennas_pos*sind(az_deg))
        std::vector<cxd> az_phase(A);
        double sin_az = std::sin(tgt.az_deg * PI / 180.0);  // sind() equivalent
        for (int a = 0; a < A; ++a) {
            double phi = 2.0 * PI / sensor.lambda_val
                         * sensor.antennas_pos[a] * sin_az;
            az_phase[a] = cxd(std::cos(phi), std::sin(phi));
        }

        // Outer product: currSignal[s][c][a] = range[s] * vel[c] * az[a]
        // Mirrors MATLAB reshape(reshape(...)*exp(vel)*exp(az), S, C, A)
        for (int s = 0; s < S; ++s)
            for (int c = 0; c < C; ++c)
                for (int a = 0; a < A; ++a)
                    signal.at(s, c, a) += range_phase[s] * vel_phase[c] * az_phase[a];
    }

    // Add pre-loaded noise:  signal_adc = signal_adc + sensor.noise_array
    // Mirrors MATLAB: signal_adc = signal_adc + sensor.noise_array
    for (int i = 0; i < signal.size(); ++i)
        signal.data[i] += sensor.noise_array[i];

    return signal;
}

// =============================================================================
// main
// =============================================================================
int main()
{
    // =========================================================================
    // SENSOR INITIALISATION
    // Mirrors MATLAB %% init block
    // =========================================================================
    Sensor sensor;

    sensor.c0            = 299792458.0;
    sensor.rg_m          = 0.5;
    sensor.B_Hz          = sensor.c0 / (2.0 * sensor.rg_m);
    sensor.fc            = 76.5e9;
    sensor.lambda_val    = sensor.c0 / sensor.fc;
    sensor.nofSamples    = 512;
    sensor.nofChirps     = 256;
    sensor.nofRxAntennas = 16;
    sensor.fs            = 10e6;
    sensor.dt            = 1.0 / sensor.fs;
    sensor.noise         = 0.1 * 100.0;

    // slope (MHz/us) = B_Hz/1e6 / ((S-1)*dt/1us)
    sensor.slope_MHz_us = (sensor.B_Hz / 1e6)
                          / ((sensor.nofSamples - 1) * sensor.dt / 1e-6);

    // chirp time rounded to 10 us
    sensor.chirp_time_s = std::ceil(sensor.nofSamples * sensor.dt / 10e-6) * 10e-6;

    // measurement period & Doppler resolution
    sensor.period_s    = sensor.chirp_time_s * sensor.nofChirps;
    sensor.doppler_res = sensor.lambda_val / (2.0 * sensor.period_s);

    // Axis vectors
    int S = sensor.nofSamples, C = sensor.nofChirps, A = sensor.nofRxAntennas;

    sensor.Ranges_m.resize(S);
    for (int i = 0; i < S; ++i) sensor.Ranges_m[i] = i * sensor.rg_m;

    sensor.Velocities_ms.resize(C);
    for (int i = 0; i < C; ++i)
        sensor.Velocities_ms[i] = (i - C / 2) * sensor.doppler_res;

    sensor.antennas_pos.resize(A);
    for (int i = 0; i < A; ++i)
        sensor.antennas_pos[i] = i * (sensor.lambda_val / 2.0);

    sensor.Azimuths_deg.resize(A);
    for (int i = 0; i < A; ++i) {
        double val = (i - A / 2.0) / A / 0.5;
        val = std::max(-1.0, std::min(1.0, val));   // clamp for asin
        sensor.Azimuths_deg[i] = std::asin(val) * 180.0 / PI;
    }

    std::printf("Sensor initialised: S=%d  C=%d  A=%d\n", S, C, A);
    std::printf("  lambda = %.6e m\n",  sensor.lambda_val);
    std::printf("  slope  = %.4f MHz/us\n", sensor.slope_MHz_us);
    std::printf("  T_chirp= %.2f us\n", sensor.chirp_time_s / 1e-6);
    std::printf("  v_res  = %.4f m/s\n", sensor.doppler_res);

    // =========================================================================
    // LOAD NOISE FROM noise_data.mat
    // =========================================================================
    load_noise_mat(sensor, "noise_data.mat");

    // =========================================================================
    // SCENARIO DEFINITION
    // Mirrors MATLAB %% define scenario block.
    // With b_detailed_figures=true the kinematic loop runs once with
    // fixed values — that is what we replicate here.
    // =========================================================================
    double x = 200.0, y = 50.0, z = 0.0;
    double v_x = 15.0, v_y = 0.0;

    // %% cartesian to spherical  [azi, elevation, r] = cart2sph(x, y, z)
    double azi, elevation, r;
    cart2sph(x, y, z, azi, elevation, r);

    // if b_detailed_figures — override with fixed values (same as MATLAB)
    r   = 50.0;
    azi = -30.0 / 180.0 * PI;
    v_x = 5.0 / (0.5 * std::sqrt(3.0));   // ≈ 5.7735 m/s
    v_y = 0.0;
    sph2cart(azi, 0.0, r, x, y, z);
    std::printf("Scenario: x=%.4f  y=%.4f  z=%.4f\n", x, y, z);

    // Load targets from radar_targets.mat 
    std::vector<Target> targets = load_targets_mat("radar_targets.mat");

    std::printf("Targets defined: %zu\n", targets.size());
    for (size_t i = 0; i < targets.size(); ++i)
        std::printf("  [%zu] R=%.1f m  az=%.1f deg  v=%.3f m/s  rcs=%.1f dBsm\n",
                    i+1, targets[i].R_m, targets[i].az_deg,
                    targets[i].v_ms, targets[i].rcs_dBsm);

    // =========================================================================
    // f_calcSignal — ADC signal generation
    // Mirrors MATLAB: signal_adc = f_calcSignal(sensor, target)
    // =========================================================================
    std::printf("\nCalculating ADC signal...\n");
    Array3D signal_adc = f_calcSignal(sensor, targets);
    std::printf("ADC signal: shape [%d x %d x %d]\n", S, C, A);

    // =========================================================================
    // RANGE FFT
    // Mirrors MATLAB:
    //   rangeFFT_window = repmat(chebwin(S), [1 C A])
    //   rangeFFT = fft(signal_adc .* rangeFFT_window, S, 1)
    // =========================================================================
    std::printf("Computing Range FFT...\n");
    std::vector<double> win_r = chebwin(S, 100.0);
    Array3D rangeFFT = signal_adc;               // copy — will be modified in place
    apply_window_axis0(rangeFFT, win_r);
    fft_axis0(rangeFFT);

    // =========================================================================
    // DOPPLER FFT
    // Mirrors MATLAB:
    //   rangeDopplerFFT_window = shiftdim(repmat(chebwin(C), [1 A S]), 2)
    //   rangeDopplerFFT = fftshift(fft(rangeFFT .* win, C, 2), 2)
    // =========================================================================
    std::printf("Computing Doppler FFT...\n");
    std::vector<double> win_d = chebwin(C, 100.0);
    Array3D rangeDopplerFFT = rangeFFT;
    apply_window_axis1(rangeDopplerFFT, win_d);
    fft_axis1(rangeDopplerFFT);
    fftshift_axis1(rangeDopplerFFT);

    // =========================================================================
    // AZIMUTH FFT
    // Mirrors MATLAB:
    //   azimuthFFT_window = shiftdim(repmat(chebwin(A, 30), [1 S C]), 1)
    //   radarCube = fftshift(fft(rangeDopplerFFT .* win, A, 3), 3)
    // =========================================================================
    std::printf("Computing Azimuth FFT...\n");
    std::vector<double> win_az = chebwin(A, 30.0);
    Array3D radarCube = rangeDopplerFFT;
    apply_window_axis2(radarCube, win_az);
    fft_axis2(radarCube);
    fftshift_axis2(radarCube);

    // radarCube_dB = 20*log10(abs(radarCube))
    // Mirrors MATLAB: radarCube_dB = 20*log10(abs(radarCube))
    std::vector<double> radarCube_dB(static_cast<size_t>(S)*C*A);
    for (int i = 0; i < S*C*A; ++i)
        radarCube_dB[i] = 20.0 * std::log10(std::abs(radarCube.data[i]) + 1e-300);

    // =========================================================================
    // CFAR NOISE FLOOR ESTIMATION
    // Mirrors MATLAB:
    //   Bsorted_dB = sort(max(radarCube_dB, [], 3), 2)
    //   CFAR_hist  = round(0.77 * size(Bsorted_dB, 2))
    //   noise_rg_dB = Bsorted_dB(:, CFAR_hist)
    // =========================================================================
    std::printf("Computing CFAR noise floor...\n");

    // Step 1: max over azimuth (axis 2) → [S, C]
    std::vector<double> maxAz(static_cast<size_t>(S)*C, -1e300);
    for (int s = 0; s < S; ++s)
        for (int c = 0; c < C; ++c)
            for (int a = 0; a < A; ++a) {
                double v = radarCube_dB[s*C*A + c*A + a];
                if (v > maxAz[s*C + c]) maxAz[s*C + c] = v;
            }

    // Step 2: sort each row (along C) — for each range bin s, sort its C values
    // Mirrors MATLAB: sort(maxAz, 2)  → ascending sort along dim 2
    std::vector<double> Bsorted(static_cast<size_t>(S)*C);
    for (int s = 0; s < S; ++s) {
        std::vector<double> row(C);
        for (int c = 0; c < C; ++c) row[c] = maxAz[s*C + c];
        std::sort(row.begin(), row.end());
        for (int c = 0; c < C; ++c) Bsorted[s*C + c] = row[c];
    }

    // Step 3: 77th-percentile column (1-based in MATLAB → 0-based in C++)
    int CFAR_hist = static_cast<int>(std::round(0.77 * C)) - 1;  // 0-based
    CFAR_hist = std::max(0, std::min(C - 1, CFAR_hist));

    // noise_rg_dB[s] = Bsorted[s][CFAR_hist]
    std::vector<double> noise_rg_dB(S);
    for (int s = 0; s < S; ++s)
        noise_rg_dB[s] = Bsorted[s*C + CFAR_hist];

    // =========================================================================
    // PEAK DETECTION
    // Mirrors MATLAB:
    //   peaks    = radarCube_dB > (noise_rg_dB + 10)  [S, C, A] bool
    //   peaks_2D = any(peaks, 3)                        [S, C]   bool
    // =========================================================================
    std::vector<bool> peaks(static_cast<size_t>(S)*C*A, false);
    for (int s = 0; s < S; ++s)
        for (int c = 0; c < C; ++c)
            for (int a = 0; a < A; ++a)
                peaks[s*C*A + c*A + a] =
                    (radarCube_dB[s*C*A + c*A + a] > (noise_rg_dB[s] + 10.0));

    std::vector<bool> peaks_2D(static_cast<size_t>(S)*C, false);
    for (int s = 0; s < S; ++s)
        for (int c = 0; c < C; ++c)
            for (int a = 0; a < A; ++a)
                if (peaks[s*C*A + c*A + a]) peaks_2D[s*C + c] = true;

    // =========================================================================
    // GLOBAL MAXIMUM AND -3 dB PEAKS
    // Mirrors MATLAB:
    //   [maxCube, indMax] = max(abs(radarCube(:)))
    //   peaksIdx = find(abs(radarCube) > maxCube/2)
    //   [maxRangeBin, maxDopplerBin, maxAzBin] = ind2sub(...)
    // =========================================================================
    double maxCube = 0.0;
    int    indMax  = 0;
    for (int i = 0; i < S*C*A; ++i) {
        double mag = std::abs(radarCube.data[i]);
        if (mag > maxCube) { maxCube = mag; indMax = i; }
    }

    // Convert flat C++ row-major index to (s, c, a)
    int maxRangeBin   = indMax / (C * A);
    int maxDopplerBin = (indMax / A) % C;
    int maxAzBin      = indMax % A;

    // -3 dB peak list: abs > maxCube / 2
    std::vector<int> Xv, Yv, Zv;
    for (int s = 0; s < S; ++s)
        for (int c = 0; c < C; ++c)
            for (int a = 0; a < A; ++a)
                if (std::abs(radarCube.at(s, c, a)) > maxCube / 2.0) {
                    Xv.push_back(s); Yv.push_back(c); Zv.push_back(a);
                }

    std::printf("\n--- Peak detection results ---\n");
    std::printf("  maxCube       = %.4f\n", maxCube);
    std::printf("  maxRangeBin   = %d (%.2f m)\n",
                maxRangeBin,   sensor.Ranges_m[maxRangeBin]);
    std::printf("  maxDopplerBin = %d (%.3f m/s)\n",
                maxDopplerBin, sensor.Velocities_ms[maxDopplerBin]);
    std::printf("  maxAzBin      = %d (%.2f deg)\n",
                maxAzBin,      sensor.Azimuths_deg[maxAzBin]);
    std::printf("  -3dB peaks    = %zu bins\n", Xv.size());

    // Count CFAR detections
    int nDetections = 0;
    for (bool v : peaks_2D) if (v) ++nDetections;
    std::printf("  CFAR peaks_2D = %d  (out of %d range-Doppler bins)\n",
                nDetections, S * C);

    // =========================================================================
    // EXPORT radarCube TO .mat FOR COMPARISON WITH MATLAB AND PYTHON
    // Mirrors MATLAB: save('radar_cube_matlab.mat', 'radarCube', ...)
    // Output file: radar_cube_cpp.mat
    // Use compare_radar_cube.py to compare against radar_cube_matlab.mat
    // =========================================================================
    std::printf("\nSaving radar_cube_cpp.mat...\n");
    save_radar_cube_mat(radarCube,
                        maxRangeBin, maxDopplerBin, maxAzBin,
                        "radar_cube_cpp.mat",
                        radarCube_dB, peaks_2D);

    std::printf("\nFinished.\n");
    return 0;
}
