#pragma once
// =============================================================================
// radar_defs.h — Sensor struct, Target struct, 3-D array helper
// Mirrors MATLAB sensor struct and target(i) struct exactly.
// Memory layout: row-major [s][c][a] → flat index s*C*A + c*A + a
// =============================================================================
#include <complex>
#include <vector>
#include <cmath>
#include <stdexcept>

using cxd = std::complex<double>;
static constexpr double PI = 3.14159265358979323846;

// ── Sensor (mirrors MATLAB sensor struct) ────────────────────────────────────
struct Sensor {
    // Physical constants
    double c0;              // speed of light (m/s)
    double rg_m;            // range gate length (m)
    double B_Hz;            // chirp bandwidth (Hz)
    double fc;              // carrier frequency (Hz)
    double lambda_val;      // wavelength (m)  — 'lambda' is reserved in Python

    // Sampling
    int    nofSamples;      // ADC samples per chirp
    int    nofChirps;       // chirps per frame
    int    nofRxAntennas;   // virtual RX antennas
    double fs;              // sampling frequency (Hz)
    double dt;              // sampling period (s)
    double noise;           // noise amplitude scalar

    // Derived parameters
    double slope_MHz_us;    // FMCW slope (MHz/us)
    double chirp_time_s;    // chirp duration rounded to 10us
    double period_s;        // total measurement period (s)
    double doppler_res;     // Doppler resolution (m/s)

    // Axis vectors
    std::vector<double> Ranges_m;       // (nofSamples,)
    std::vector<double> Velocities_ms;  // (nofChirps,)
    std::vector<double> antennas_pos;   // (nofRxAntennas,) physical positions
    std::vector<double> Azimuths_deg;   // (nofRxAntennas,) angles in degrees

    // Noise loaded from noise_data.mat — replaces randn inside f_calcSignal
    // Layout: row-major [s][c][a]
    std::vector<cxd> noise_array;       // size = nofSamples*nofChirps*nofRxAntennas
};

// ── Target (mirrors MATLAB target(i) struct) ─────────────────────────────────
struct Target {
    double R_m;       // range (m)
    double az_deg;    // azimuth (degrees)
    double v_ms;      // radial velocity (m/s)
    double rcs_dBsm;  // radar cross section (dBsm)
};

// ── 3-D complex array, row-major layout [s][c][a] ────────────────────────────
// Equivalent to MATLAB complex(zeros(S, C, A, 'double'))
struct Array3D {
    std::vector<cxd> data;
    int S, C, A;

    Array3D() : S(0), C(0), A(0) {}
    Array3D(int s, int c, int a)
        : S(s), C(c), A(a), data(static_cast<size_t>(s) * c * a, cxd{0.0, 0.0}) {}

    // Element access — logical indices match MATLAB radarCube(s+1, c+1, a+1)
    inline cxd&       at(int s, int c, int a)
        { return data[static_cast<size_t>(s)*C*A + c*A + a]; }
    inline const cxd& at(int s, int c, int a) const
        { return data[static_cast<size_t>(s)*C*A + c*A + a]; }

    int size() const { return S * C * A; }
};

// ── Coordinate conversions (same convention as MATLAB cart2sph / sph2cart) ───
// MATLAB: [azi, elevation, r] = cart2sph(x, y, z)
//   azi       = atan2(y, x)            [radians, in xy-plane from x-axis]
//   elevation = atan2(z, sqrt(x²+y²))
//   r         = sqrt(x²+y²+z²)
inline void cart2sph(double x, double y, double z,
                     double& azi, double& elevation, double& r)
{
    r         = std::sqrt(x*x + y*y + z*z);
    elevation = std::atan2(z, std::sqrt(x*x + y*y));
    azi       = std::atan2(y, x);
}

// MATLAB: [x, y, z] = sph2cart(azi, elevation, r)
inline void sph2cart(double azi, double elevation, double r,
                     double& x, double& y, double& z)
{
    x = r * std::cos(elevation) * std::cos(azi);
    y = r * std::cos(elevation) * std::sin(azi);
    z = r * std::sin(elevation);
}
