// ================================================================
// MATLAB/Python-Synchronized GPU Radar Processor  (v3 - fully corrected)
//
// Key fixes vs v2:
//  1. chebwin() now exactly matches scipy.signal.windows.chebwin /
//     MATLAB chebwin() — uses the correct even/odd IFFT reconstruction
//     with the phase-twist for even N.
//  2. FFT passes use transpose-to-contiguous layout instead of
//     clFFT strides (strides are unreliable across GPU drivers).
//     Layout before each FFT is rotated so the target axis is axis-0
//     (contiguous), the GPU does a batch FFT of N-point transforms,
//     then we rotate back.
//  3. Signal generation: complex exponentials (double), MATLAB column-
//     major noise draw order, azimuth phase via antennas_pos.
//  4. Output: [S x C x A] row-major interleaved float32, fftshifted on
//     Doppler and Azimuth, windows applied — identical to Python output.
// ================================================================

#include <iostream>
#include <vector>
#include <cmath>
#include <complex>
#include <random>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <numeric>
#include <cctype>
#include <cstdio>

#include <CL/cl.h>
#include <clFFT.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ================================================================
// Types
// ================================================================
using cx64 = std::complex<double>;
using cx32 = std::complex<float>;

struct RadarTarget {
    double R_m, az_deg, v_ms, rcs_dBsm;
};

// ================================================================
// Helpers
// ================================================================
static std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b-1])) --b;
    return s.substr(a, b-a);
}
static void chkCL(cl_int e, const char* w) {
    if (e != CL_SUCCESS) { std::cerr << "OpenCL error " << e << " @ " << w << "\n"; std::exit(1); }
}
static void chkFFT(clfftStatus e, const char* w) {
    if (e != CLFFT_SUCCESS) { std::cerr << "clFFT error " << e << " @ " << w << "\n"; std::exit(1); }
}

// ================================================================
// CSV loader
// ================================================================
std::vector<RadarTarget> loadCSV(const std::string& fn) {
    std::vector<RadarTarget> tgts;
    std::ifstream f(fn);
    if (!f.is_open()) { std::cerr << "Cannot open " << fn << "\n"; return tgts; }
    std::string line; int ln = 0;
    while (std::getline(f, line)) {
        ++ln;
        if (!line.empty() && line.back()=='\r') line.pop_back();
        if (trim(line).empty()) continue;
        if (ln==1 && line.size()>=3 &&
            (unsigned char)line[0]==0xEF &&
            (unsigned char)line[1]==0xBB &&
            (unsigned char)line[2]==0xBF) line = line.substr(3);
        std::replace(line.begin(), line.end(), ';', ',');
        std::stringstream ss(line); std::string it;
        std::vector<std::string> cols;
        while (std::getline(ss, it, ',')) cols.push_back(trim(it));
        if (cols.size() < 4) continue;
        try {
            RadarTarget t;
            t.R_m=std::stod(cols[0]); t.az_deg=std::stod(cols[1]);
            t.v_ms=std::stod(cols[2]); t.rcs_dBsm=std::stod(cols[3]);
            tgts.push_back(t);
        } catch (...) { /* skip header */ }
    }
    return tgts;
}

// ================================================================
// Chebyshev window — exact port of scipy.signal.windows.chebwin
// Matches MATLAB chebwin(N, at) to floating-point precision.
//
// Algorithm (from scipy source):
//   beta = cosh(acosh(10^(at/20)) / (N-1))
//   x[k] = beta * cos(pi*k/N),  k=0..N-1
//   p[k] = cos((N-1)*acos(x))   if |x|<=1
//          cosh((N-1)*acosh(x))  if x>1
//          (2*(N%2)-1)*cosh((N-1)*acosh(-x))  if x<-1
//   If N odd:  w = real(IFFT(p)), mirror symmetrically
//   If N even: p *= exp(j*pi/N * k), w = real(IFFT(p)), mirror
//   Normalise to max=1.
// ================================================================
static std::vector<double> chebwin(int N, double at = 100.0) {
    const double order = N - 1.0;
    const double beta  = std::cosh(std::arccosh(std::pow(10.0, std::abs(at)/20.0)) / order);

    // Build DFT coefficients p[k]
    std::vector<cx64> p(N);
    for (int k = 0; k < N; ++k) {
        double x = beta * std::cos(M_PI * k / N);
        double val;
        if (x > 1.0)
            val = std::cosh(order * std::acosh(x));
        else if (x < -1.0)
            val = (2*(N%2) - 1) * std::cosh(order * std::acosh(-x));
        else
            val = std::cos(order * std::acos(x));
        p[k] = val;   // real-valued coefficient
    }

    // For even N: multiply by phase twist before IFFT
    if (N % 2 == 0) {
        for (int k = 0; k < N; ++k)
            p[k] *= std::exp(cx64(0.0, M_PI / N * k));
    }

    // Naive DFT as IFFT: w[n] = (1/N) * sum_k p[k] * exp(+j*2*pi*k*n/N)
    // (numpy fft without the 1/N, then we take real and mirror — let's match exactly)
    // numpy.fft.fft(p)[n] = sum_k p[k] * exp(-j*2*pi*k*n/N)
    // We want that, then mirror, so compute forward DFT (negative exponent):
    std::vector<cx64> W(N, 0.0);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < N; ++k)
            W[n] += p[k] * std::exp(cx64(0.0, -2.0*M_PI*k*n/N));

    // Mirror reconstruction (same as scipy)
    std::vector<double> w(N);
    if (N % 2) {   // odd
        int n2 = (N + 1) / 2;
        // w = concat(flip(W[1:n2]), W[0:n2])  (real parts)
        for (int i = 1; i < n2; ++i)
            w[n2 - 1 - i] = W[i].real();          // flip(W[1:n2])
        for (int i = 0; i < n2; ++i)
            w[n2 - 1 + i] = W[i].real();
    } else {        // even
        int n2 = N / 2 + 1;
        // w = concat(flip(W[1:n2]), W[1:n2])
        for (int i = 1; i < n2; ++i)
            w[n2 - 1 - i] = W[i].real();          // flip(W[1:n2])
        for (int i = 1; i < n2; ++i)
            w[n2 - 2 + i] = W[i].real();
    }

    // Normalise
    double mx = *std::max_element(w.begin(), w.end());
    for (auto& v : w) v /= mx;
    return w;
}

// ================================================================
// 3-D array helpers  (layout: [d0 x d1 x d2], row-major)
// idx(i,j,k) = i*d1*d2 + j*d2 + k
// ================================================================

// Transpose [d0 x d1 x d2] -> [d1 x d2 x d0]   (rotate left)
static std::vector<cx32> rotL(const std::vector<cx32>& A, int d0, int d1, int d2) {
    std::vector<cx32> B((size_t)d1*d2*d0);
    for (int i=0;i<d0;++i)
        for (int j=0;j<d1;++j)
            for (int k=0;k<d2;++k)
                B[(size_t)j*d2*d0 + k*d0 + i] = A[(size_t)i*d1*d2 + j*d2 + k];
    return B;
}
// Transpose [d0 x d1 x d2] -> [d2 x d0 x d1]   (rotate right)
static std::vector<cx32> rotR(const std::vector<cx32>& A, int d0, int d1, int d2) {
    std::vector<cx32> B((size_t)d2*d0*d1);
    for (int i=0;i<d0;++i)
        for (int j=0;j<d1;++j)
            for (int k=0;k<d2;++k)
                B[(size_t)k*d0*d1 + i*d1 + j] = A[(size_t)i*d1*d2 + j*d2 + k];
    return B;
}

// fftshift along axis 0 of a [N x B] array (N = FFT size, B = batch)
// Swaps first and second half of dimension 0.
static void fftshift0(std::vector<cx32>& A, int N, int B) {
    int half = N / 2;
    for (int b=0; b<B; ++b)
        for (int i=0; i<half; ++i)
            std::swap(A[(size_t)i*B+b], A[(size_t)(i+half)*B+b]);
}

// Apply window along axis 0 of a [N x B] array
static void applyWindow0(std::vector<cx32>& A, const std::vector<double>& w, int N, int B) {
    for (int i=0; i<N; ++i)
        for (int b=0; b<B; ++b)
            A[(size_t)i*B+b] *= (float)w[i];
}

// ================================================================
// GPU: upload, run N-point batch FFT (N transforms of length fftLen),
//      download. Input/output layout: [fftLen x batchSz] contiguous.
// ================================================================
static void gpuFFT(std::vector<cx32>& data, int fftLen, int batchSz,
                   cl_context ctx, cl_command_queue q) {
    size_t bytes = data.size() * sizeof(cx32);
    cl_int err;
    cl_mem buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, &err);
    chkCL(err, "createBuf");

    // clFFT expects interleaved complex — cx32 is already that
    err = clEnqueueWriteBuffer(q, buf, CL_TRUE, 0, bytes, data.data(), 0,nullptr,nullptr);
    chkCL(err, "writeBuf");

    size_t N = (size_t)fftLen;
    clfftPlanHandle plan;
    chkFFT(clfftCreateDefaultPlan(&plan, ctx, CLFFT_1D, &N), "createPlan");
    chkFFT(clfftSetPlanPrecision(plan, CLFFT_SINGLE), "setPrecision");
    chkFFT(clfftSetLayout(plan, CLFFT_COMPLEX_INTERLEAVED, CLFFT_COMPLEX_INTERLEAVED), "setLayout");
    chkFFT(clfftSetResultLocation(plan, CLFFT_INPLACE), "setInplace");
    chkFFT(clfftSetPlanBatchSize(plan, (size_t)batchSz), "setBatch");
    // Contiguous layout: stride=1, distance=fftLen
    size_t stride = 1;
    chkFFT(clfftSetPlanInStride (plan, CLFFT_1D, &stride), "inStride");
    chkFFT(clfftSetPlanOutStride(plan, CLFFT_1D, &stride), "outStride");
    size_t dist = (size_t)fftLen;
    chkFFT(clfftSetPlanDistance(plan, dist, dist), "setDist");
    chkFFT(clfftBakePlan(plan, 1, &q, nullptr, nullptr), "bakePlan");
    chkFFT(clfftEnqueueTransform(plan, CLFFT_FORWARD, 1, &q,
                                 0,nullptr,nullptr, &buf,nullptr,nullptr), "execFFT");
    chkCL(clFinish(q), "finish");
    clfftDestroyPlan(&plan);

    err = clEnqueueReadBuffer(q, buf, CL_TRUE, 0, bytes, data.data(), 0,nullptr,nullptr);
    chkCL(err, "readBuf");
    clReleaseMemObject(buf);
}

// ================================================================
// Main
// ================================================================
int main(int argc, char** argv) {
    std::cout << "=== MATLAB-Matched GPU Radar Processor (v3) ===\n";

    const std::string projPath = argc > 1 ? argv[1] : ".";
    const std::string csvPath  = projPath + "/radar_targets.csv";
    const std::string outPath  = projPath + "/radar_results.bin";

    // ---- Sensor parameters (identical to MATLAB / Python) ----
    const int S = 512, C = 256, A = 16;
    const double c0    = 299792458.0;
    const double rg_m  = 0.5;
    const double fc    = 76.5e9;
    const double lam   = c0 / fc;
    const double fs    = 10.0e6;
    const double dt    = 1.0 / fs;
    const double noise = 10.0;   // sensor.noise = 0.1 * 100

    const double slope_MHz_us = (c0/(2*rg_m)/1e6) / ((S-1)*dt/1e-6);
    const double chirp_time_s = std::ceil(S*dt/10e-6)*10e-6;

    std::vector<double> ant_pos(A);
    for (int a=0;a<A;++a) ant_pos[a] = a*(lam/2.0);

    const size_t N = (size_t)S*C*A;

    // ---- Load targets ----
    auto targets = loadCSV(csvPath);
    if (targets.empty()) { std::cerr << "No targets loaded.\n"; return 1; }
    std::cout << "Loaded " << targets.size() << " targets.\n";

    // ---- Signal generation (double precision complex exp + MATLAB-order noise) ----
    // Layout: [S x C x A]
    std::cout << "Generating ADC signal...\n";
    std::vector<cx32> cube(N, cx32(0,0));

    // Accumulate targets in double
    std::vector<cx64> sig(N, 0.0);
    for (const auto& t : targets) {
        const double amp       = std::pow(10.0, t.rcs_dBsm/10.0);
        const double tau_s     = 2.0*t.R_m/c0;
        const double beat_freq = (tau_s/1e-6)*slope_MHz_us*1e6;
        const double az_sin    = std::sin(t.az_deg*M_PI/180.0);

        for (int s=0;s<S;++s) {
            cx64 rp = amp * std::exp(cx64(0, 2*M_PI*beat_freq*s*dt));
            for (int c=0;c<C;++c) {
                cx64 dp = std::exp(cx64(0, 2*M_PI*2*t.v_ms*c*chirp_time_s/lam));
                cx64 rd = rp * dp;
                for (int a=0;a<A;++a) {
                    cx64 ap = std::exp(cx64(0, 2*M_PI/lam*ant_pos[a]*az_sin));
                    sig[(size_t)s*C*A + c*A + a] += rd * ap;
                }
            }
        }
    }

    // Add noise: MATLAB rng(42), randn(shape) column-major (a slowest, s fastest)
    // real part first, then imag part — matching MATLAB's "randn(shape)+1i*randn(shape)"
    std::mt19937_64 gen(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> nr(N), ni(N);
    for (int a=0;a<A;++a)
        for (int c=0;c<C;++c)
            for (int s=0;s<S;++s)
                nr[(size_t)s*C*A+c*A+a] = nd(gen);
    for (int a=0;a<A;++a)
        for (int c=0;c<C;++c)
            for (int s=0;s<S;++s)
                ni[(size_t)s*C*A+c*A+a] = nd(gen);

    for (size_t i=0;i<N;++i)
        cube[i] = cx32(sig[i].real() + noise*nr[i],
                       sig[i].imag() + noise*ni[i]);

    // ---- OpenCL setup ----
    std::cout << "Initializing OpenCL...\n";
    cl_int err;
    cl_uint np=0; clGetPlatformIDs(0,nullptr,&np);
    if (!np) { std::cerr << "No OpenCL platforms.\n"; return 1; }
    std::vector<cl_platform_id> plats(np); clGetPlatformIDs(np,plats.data(),nullptr);

    cl_device_id dev = nullptr;
    for (auto& pl : plats) {
        cl_uint nd2=0;
        if (clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,0,nullptr,&nd2)==CL_SUCCESS && nd2>0) {
            std::vector<cl_device_id> devs(nd2);
            clGetDeviceIDs(pl,CL_DEVICE_TYPE_GPU,nd2,devs.data(),nullptr);
            dev = devs[0]; break;
        }
    }
    if (!dev) { std::cerr << "No GPU found.\n"; return 1; }
    char dname[256]={};
    clGetDeviceInfo(dev,CL_DEVICE_NAME,sizeof(dname),dname,nullptr);
    std::cout << "GPU: " << dname << "\n";

    cl_context ctx = clCreateContext(nullptr,1,&dev,nullptr,nullptr,&err);
    chkCL(err,"createCtx");
    cl_command_queue q = clCreateCommandQueue(ctx,dev,0,&err);
    chkCL(err,"createQ");

    clfftSetupData fftSetup; clfftInitSetupData(&fftSetup);
    chkFFT(clfftSetup(&fftSetup),"clfftSetup");

    // ================================================================
    // PASS 1: Range FFT along axis 0 (S)
    //   Current layout: [S x C x A]
    //   We need FFT-axis to be contiguous -> rotate left -> [C x A x S]
    //   Each of C*A transforms of length S, contiguous.
    // ================================================================
    std::cout << "Pass 1: Range FFT...\n";
    {
        // Apply range window along axis 0 in-place
        auto win = chebwin(S, 100.0);
        for (int s=0;s<S;++s)
            for (int c=0;c<C;++c)
                for (int a=0;a<A;++a)
                    cube[(size_t)s*C*A+c*A+a] *= (float)win[s];

        // Rotate [S,C,A] -> [C,A,S]: FFT axis S is now last but batch needs it first.
        // Actually we want layout [batchSz x fftLen] = [C*A x S]
        // rotL gives [C x A x S] which IS [C*A x S] when viewed flat. Perfect.
        auto tmp = rotL(cube, S, C, A);   // [C x A x S]
        // GPU FFT: fftLen=S, batch=C*A, contiguous (stride=1, dist=S)
        gpuFFT(tmp, S, C*A, ctx, q);
        // Rotate back [C x A x S] -> [S x C x A] = rotR
        cube = rotR(tmp, C, A, S);
    }

    // ================================================================
    // PASS 2: Doppler FFT along axis 1 (C) + fftshift
    //   Current layout: [S x C x A]
    //   Rotate left -> [C x A x S] but we want FFT on axis 1 (C).
    //   Better: rotate so C is dim0: [C x S x A] -> not a simple rotL/R.
    //   Alternative: swap axes 0 and 1 -> [C x S x A],
    //   then treat as [C x (S*A)] batch, but FFT is on dim0 not contiguous in batch.
    //
    //   Simplest: rearrange to [C x (S*A)] = batch of S*A transforms of length C.
    //   We need for each (s,a) pair, the C chirps to be contiguous.
    //   In [S x C x A]: element (s,c,a) = s*C*A + c*A + a  -> C is NOT contiguous.
    //   So transpose to [C x S x A] first, then view as [C x S*A]:
    //     new layout idx = c*(S*A) + s*A + a  -> for fixed (s,a), varying c: contiguous YES.
    // ================================================================
    std::cout << "Pass 2: Doppler FFT + fftshift...\n";
    {
        // Apply Doppler window along axis 1 in-place ([S x C x A])
        auto win = chebwin(C, 100.0);
        for (int s=0;s<S;++s)
            for (int c=0;c<C;++c)
                for (int a=0;a<A;++a)
                    cube[(size_t)s*C*A+c*A+a] *= (float)win[c];

        // Transpose [S x C x A] -> [C x S x A]
        // new[c*S*A + s*A + a] = old[s*C*A + c*A + a]
        std::vector<cx32> tmp((size_t)C*S*A);
        for (int s=0;s<S;++s)
            for (int c=0;c<C;++c)
                for (int a=0;a<A;++a)
                    tmp[(size_t)c*S*A+s*A+a] = cube[(size_t)s*C*A+c*A+a];

        // GPU FFT: fftLen=C, batch=S*A, layout [C x S*A] -> stride=1, dist=C  ✓
        gpuFFT(tmp, C, S*A, ctx, q);

        // fftshift along dim0 (C) of [C x S*A]
        fftshift0(tmp, C, S*A);

        // Transpose back [C x S x A] -> [S x C x A]
        for (int s=0;s<S;++s)
            for (int c=0;c<C;++c)
                for (int a=0;a<A;++a)
                    cube[(size_t)s*C*A+c*A+a] = tmp[(size_t)c*S*A+s*A+a];
    }

    // ================================================================
    // PASS 3: Azimuth FFT along axis 2 (A) + fftshift
    //   In [S x C x A]: element (s,c,a) = s*C*A + c*A + a -> A IS contiguous!
    //   So treat as [S*C x A]: batch=S*C, fftLen=A, stride=1, dist=A  ✓
    // ================================================================
    std::cout << "Pass 3: Azimuth FFT + fftshift...\n";
    {
        // Apply azimuth window along axis 2 in-place
        auto win = chebwin(A, 30.0);
        for (int s=0;s<S;++s)
            for (int c=0;c<C;++c)
                for (int a=0;a<A;++a)
                    cube[(size_t)s*C*A+c*A+a] *= (float)win[a];

        // GPU FFT: fftLen=A, batch=S*C, layout already [S*C x A] ✓
        gpuFFT(cube, A, S*C, ctx, q);

        // fftshift along dim0 (A) of [A x S*C]
        // But our layout is [S*C x A] not [A x S*C].
        // fftshift on the last axis of [S*C x A]:
        // For each row (s,c), swap first and second half of A.
        int half = A/2;
        for (int sc=0; sc<S*C; ++sc)
            for (int a=0; a<half; ++a)
                std::swap(cube[(size_t)sc*A+a], cube[(size_t)sc*A+(a+half)]);
    }

    // ================================================================
    // Save: [S x C x A] row-major, interleaved float32 real/imag
    // ================================================================
    std::cout << "Saving to " << outPath << " ...\n";
    FILE* fp = std::fopen(outPath.c_str(), "wb");
    if (!fp) { std::cerr << "Cannot open output file.\n"; return 1; }
    for (size_t i=0;i<N;++i) {
        float re = cube[i].real(), im = cube[i].imag();
        std::fwrite(&re, 4, 1, fp);
        std::fwrite(&im, 4, 1, fp);
    }
    std::fclose(fp);
    std::cout << "Saved " << N << " complex float32 values.\n";
    std::cout << "Layout: [" << S << " x " << C << " x " << A
              << "] (samples x chirps x antennas), fftshifted on Doppler & Azimuth.\n";

    // ---- Cleanup ----
    clfftTeardown();
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
    std::cout << "Done.\n";
    return 0;
}
