#pragma once
// =============================================================================
// fft_cheb.h — Cooley-Tukey radix-2 FFT + fftshift + Chebyshev window
//
// No external dependencies — pure standard C++ (<complex>, <vector>, <cmath>).
// All sizes in this project (512, 256, 16) are powers of 2 → radix-2 is exact.
//
// Convention matches MATLAB:
//   fft()     → forward DFT, NO 1/N normalisation
//   ifft()    → inverse DFT, divides by N
//   fftshift  → circular shift by N/2 (moves DC to centre)
// =============================================================================
#include "radar_defs.h"
#include <algorithm>
#include <numeric>

// ── 1-D in-place FFT (Cooley-Tukey radix-2, iterative) ──────────────────────
// N must be a power of 2.
// inverse=false → forward FFT  (matches MATLAB fft)
// inverse=true  → inverse FFT  (matches MATLAB ifft, divides by N)
inline void fft_inplace(std::vector<cxd>& x, bool inverse = false)
{
    int N = static_cast<int>(x.size());

    // Bit-reversal permutation
    for (int i = 1, j = 0; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }

    // Butterfly stages
    for (int len = 2; len <= N; len <<= 1) {
        double ang = 2.0 * PI / len * (inverse ? 1.0 : -1.0);
        cxd wlen(std::cos(ang), std::sin(ang));
        for (int i = 0; i < N; i += len) {
            cxd w(1.0, 0.0);
            for (int j = 0; j < len / 2; ++j) {
                cxd u = x[i + j];
                cxd v = x[i + j + len / 2] * w;
                x[i + j]           = u + v;
                x[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }

    // Inverse: divide by N  (MATLAB ifft behaviour)
    if (inverse)
        for (auto& v : x) v /= static_cast<double>(N);
}

// ── 3-D FFT along axis 0 (S dimension) ──────────────────────────────────────
// Equivalent to MATLAB:  fft(signal_adc, nofSamples, 1)
inline void fft_axis0(Array3D& arr)
{
    std::vector<cxd> buf(arr.S);
    for (int c = 0; c < arr.C; ++c)
        for (int a = 0; a < arr.A; ++a) {
            for (int s = 0; s < arr.S; ++s) buf[s] = arr.at(s, c, a);
            fft_inplace(buf);
            for (int s = 0; s < arr.S; ++s) arr.at(s, c, a) = buf[s];
        }
}

// ── 3-D FFT along axis 1 (C dimension) ──────────────────────────────────────
// Equivalent to MATLAB:  fft(rangeFFT, nofChirps, 2)
inline void fft_axis1(Array3D& arr)
{
    std::vector<cxd> buf(arr.C);
    for (int s = 0; s < arr.S; ++s)
        for (int a = 0; a < arr.A; ++a) {
            for (int c = 0; c < arr.C; ++c) buf[c] = arr.at(s, c, a);
            fft_inplace(buf);
            for (int c = 0; c < arr.C; ++c) arr.at(s, c, a) = buf[c];
        }
}

// ── 3-D FFT along axis 2 (A dimension) ──────────────────────────────────────
// Equivalent to MATLAB:  fft(rangeDopplerFFT, nofRxAntennas, 3)
inline void fft_axis2(Array3D& arr)
{
    std::vector<cxd> buf(arr.A);
    for (int s = 0; s < arr.S; ++s)
        for (int c = 0; c < arr.C; ++c) {
            for (int a = 0; a < arr.A; ++a) buf[a] = arr.at(s, c, a);
            fft_inplace(buf);
            for (int a = 0; a < arr.A; ++a) arr.at(s, c, a) = buf[a];
        }
}

// ── fftshift along axis 1 (C dimension) ─────────────────────────────────────
// Equivalent to MATLAB:  fftshift(..., 2)
// Circular-shifts by C/2 so DC moves to bin C/2.
inline void fftshift_axis1(Array3D& arr)
{
    int half = arr.C / 2;
    std::vector<cxd> buf(arr.C);
    for (int s = 0; s < arr.S; ++s)
        for (int a = 0; a < arr.A; ++a) {
            for (int c = 0; c < arr.C; ++c) buf[c] = arr.at(s, c, a);
            std::rotate(buf.begin(), buf.begin() + half, buf.end());
            for (int c = 0; c < arr.C; ++c) arr.at(s, c, a) = buf[c];
        }
}

// ── fftshift along axis 2 (A dimension) ─────────────────────────────────────
// Equivalent to MATLAB:  fftshift(..., 3)
inline void fftshift_axis2(Array3D& arr)
{
    int half = arr.A / 2;
    std::vector<cxd> buf(arr.A);
    for (int s = 0; s < arr.S; ++s)
        for (int c = 0; c < arr.C; ++c) {
            for (int a = 0; a < arr.A; ++a) buf[a] = arr.at(s, c, a);
            std::rotate(buf.begin(), buf.begin() + half, buf.end());
            for (int a = 0; a < arr.A; ++a) arr.at(s, c, a) = buf[a];
        }
}

// ── Chebyshev (Dolph-Chebyshev) window ───────────────────────────────────────
// Equivalent to MATLAB:  chebwin(N)          → at = 100 dB (default)
//                        chebwin(N, 30)      → at = 30 dB
//
// Algorithm:
//   1. beta = cosh(acosh(10^(at/20)) / (N-1))
//   2. W(k) = T_{N-1}(beta·cos(π·k/(N-1)))  for k = 0..N-1
//   3. w    = real(ifft(W))  normalised so max(w) = 1
//
// T_n(x) = cos(n·arccos(x))   for |x| ≤ 1
//         = cosh(n·arccosh(|x|)) · sign  for |x| > 1
/*inline std::vector<double> chebwin(int N, double at = 100.0)
{
    if (N == 1) return {1.0};

    int    order = N - 1;
    double beta  = std::cosh(std::acosh(std::pow(10.0, at / 20.0)) / order);

    // Frequency-domain Chebyshev polynomial samples
    std::vector<cxd> W(N);
    for (int k = 0; k < N; ++k) {
        double x  = beta * std::cos(PI * k / order);
        double Tn;
        if (std::abs(x) <= 1.0) {
            Tn = std::cos(order * std::acos(x));
        } else if (x > 1.0) {
            Tn = std::cosh(order * std::acosh(x));
        } else {
            // x < -1
            Tn = (order % 2 == 0)
                ?  std::cosh(order * std::acosh(-x))
                : -std::cosh(order * std::acosh(-x));
        }
        W[k] = {Tn, 0.0};
    }

    // IFFT → time-domain window  (divides by N, matching MATLAB ifft)
    fft_inplace(W, /*inverse=true);

    // Take real part and normalise so max = 1
    std::vector<double> w(N);
    for (int i = 0; i < N; ++i) w[i] = W[i].real();
    double maxW = *std::max_element(w.begin(), w.end());
    for (auto& v : w) v /= maxW;

    return w;
}*/
inline std::vector<double> chebwin(int N, double at = 100.0)
{
    if (N == 1) return {1.0};

    int order = N - 1;
    double beta = std::cosh(std::acosh(std::pow(10.0, at / 20.0)) / order);

    std::vector<cxd> W(N);
    for (int k = 0; k < N; ++k) {
        // Muestreo correcto: de 0 a PI (frecuencia normalizada)
        double x = beta * std::cos(PI * k / N);
        double Tn;
        if (std::abs(x) <= 1.0) {
            Tn = std::cos(order * std::acos(x));
        } else if (x > 1.0) {
            Tn = std::cosh(order * std::acosh(x));
        } else {
            Tn = (order % 2 == 0) ? std::cosh(order * std::acosh(-x)) 
                                  : -std::cosh(order * std::acosh(-x));
        }
        // Aplicamos un desplazamiento de fase lineal para centrar la ventana en el tiempo
        double phase = -PI * k * order / N;
        W[k] = {Tn * std::cos(phase), Tn * std::sin(phase)};
    }

    // Transformada inversa para obtener los coeficientes en el tiempo
    fft_inplace(W, true);

    std::vector<double> w(N);
    for (int i = 0; i < N; ++i) w[i] = std::abs(W[i]); // Usar magnitud por precisión numérica

    // Normalizar para que el máximo sea 1.0 (comportamiento de MATLAB)
    double maxW = 0;
    for (double val : w) if (val > maxW) maxW = val;
    for (auto& v : w) v /= maxW;

    return w;
}
// ── Apply 1-D window along axis 0 of a 3-D array ────────────────────────────
// Equivalent to MATLAB:  signal_adc .* repmat(win_r, [1 C A])
inline void apply_window_axis0(Array3D& arr, const std::vector<double>& win)
{
    for (int s = 0; s < arr.S; ++s)
        for (int c = 0; c < arr.C; ++c)
            for (int a = 0; a < arr.A; ++a)
                arr.at(s, c, a) *= win[s];
}

// ── Apply 1-D window along axis 1 of a 3-D array ────────────────────────────
// Equivalent to MATLAB:  rangeFFT .* shiftdim(repmat(win_d, [1 A S]), 2)
inline void apply_window_axis1(Array3D& arr, const std::vector<double>& win)
{
    for (int s = 0; s < arr.S; ++s)
        for (int c = 0; c < arr.C; ++c)
            for (int a = 0; a < arr.A; ++a)
                arr.at(s, c, a) *= win[c];
}

// ── Apply 1-D window along axis 2 of a 3-D array ────────────────────────────
// Equivalent to MATLAB:  rangeDopplerFFT .* shiftdim(repmat(win_az, [1 S C]), 1)
inline void apply_window_axis2(Array3D& arr, const std::vector<double>& win)
{
    for (int s = 0; s < arr.S; ++s)
        for (int c = 0; c < arr.C; ++c)
            for (int a = 0; a < arr.A; ++a)
                arr.at(s, c, a) *= win[a];
}
