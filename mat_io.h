#pragma once
// =============================================================================
// mat_io.h — Read / write MATLAB .mat files using libmatio
//
// Dependency: libmatio  (MIT licence)
//   Linux:   sudo apt-get install libmatio-dev
//   Windows: vcpkg install matio  OR  conda install -c conda-forge matio
//   macOS:   brew install libmatio
//
// Two functions:
//   load_noise_mat()       — reads static_noise_array from noise_data.mat
//   save_radar_cube_mat()  — writes radarCube + peak indices to .mat
//
// Memory layout conversion:
//   MATLAB stores arrays in column-major order.
//   Element (s, c, a)  in MATLAB (1-based) = flat index  s + c*S + a*S*C  (0-based)
//   Element [s][c][a]  in C++ row-major    = flat index  s*C*A + c*A + a
// =============================================================================
#include "radar_defs.h"
#include <matio.h>
#include <stdexcept>
#include <string>
#include <cstdio>

// ── Load complex noise array from noise_data.mat ─────────────────────────────
// Reads the variable 'static_noise_array' (shape S × C × A in MATLAB)
// and stores it in sensor.noise_array with C++ row-major layout [s][c][a].
inline void load_noise_mat(Sensor& sensor, const std::string& filename)
{
    mat_t* matfp = Mat_Open(filename.c_str(), MAT_ACC_RDONLY);
    if (!matfp)
        throw std::runtime_error("Cannot open file: " + filename);

    matvar_t* var = Mat_VarRead(matfp, "static_noise_array");
    if (!var) {
        Mat_Close(matfp);
        throw std::runtime_error("Variable 'static_noise_array' not found in " + filename);
    }

    // Validate dimensions
    if (var->rank != 3 ||
        static_cast<int>(var->dims[0]) != sensor.nofSamples ||
        static_cast<int>(var->dims[1]) != sensor.nofChirps  ||
        static_cast<int>(var->dims[2]) != sensor.nofRxAntennas) {
        Mat_VarFree(var);
        Mat_Close(matfp);
        throw std::runtime_error(
            "static_noise_array dimensions do not match sensor parameters");
    }

    int S = sensor.nofSamples;
    int C = sensor.nofChirps;
    int A = sensor.nofRxAntennas;
    sensor.noise_array.resize(static_cast<size_t>(S) * C * A);

    if (!var->isComplex) {
        // Real noise — shouldn't happen with the current MATLAB code but handle it
        double* re = static_cast<double*>(var->data);
        for (int a = 0; a < A; ++a)
            for (int c = 0; c < C; ++c)
                for (int s = 0; s < S; ++s) {
                    int ml_idx  = s + c*S + a*S*C;   // MATLAB column-major (0-based)
                    int cpp_idx = s*C*A + c*A + a;    // C++ row-major
                    sensor.noise_array[cpp_idx] = {re[ml_idx], 0.0};
                }
    } else {
        // Complex noise (randn + 1i*randn) — the expected case
        auto* cdata = static_cast<mat_complex_split_t*>(var->data);
        double* re  = static_cast<double*>(cdata->Re);
        double* im  = static_cast<double*>(cdata->Im);

        for (int a = 0; a < A; ++a)
            for (int c = 0; c < C; ++c)
                for (int s = 0; s < S; ++s) {
                    int ml_idx  = s + c*S + a*S*C;
                    int cpp_idx = s*C*A + c*A + a;
                    sensor.noise_array[cpp_idx] = {re[ml_idx], im[ml_idx]};
                }
    }

    Mat_VarFree(var);
    Mat_Close(matfp);
    std::printf("Loaded: %s  (shape %d x %d x %d)\n",
                filename.c_str(), S, C, A);
}

// ── Load target matrix from radar_targets.mat ────────────────────────────────
// Reads the variable 'targets' (shape N×4 in MATLAB, real double)
// Columns: R_m | az_deg | v_ms | rcs_dBsm
// Mirrors Python: scipy.io.loadmat('radar_targets.mat')['targets']
inline std::vector<Target> load_targets_mat(const std::string& filename)
{
    mat_t* matfp = Mat_Open(filename.c_str(), MAT_ACC_RDONLY);
    if (!matfp)
        throw std::runtime_error("Cannot open file: " + filename);
 
    matvar_t* var = Mat_VarRead(matfp, "targets");
    if (!var) {
        Mat_Close(matfp);
        throw std::runtime_error("Variable 'targets' not found in " + filename);
    }
 
    if (var->rank != 2 || var->dims[1] != 4) {
        Mat_VarFree(var); Mat_Close(matfp);
        throw std::runtime_error("'targets' must be an Nx4 matrix");
    }
 
    int rows = static_cast<int>(var->dims[0]);
    double* data = static_cast<double*>(var->data);
 
    // MATLAB/libmatio stores data column-major: data[col * rows + row]
    // col 0 = R_m, col 1 = az_deg, col 2 = v_ms, col 3 = rcs_dBsm
    std::vector<Target> targets(rows);
    for (int i = 0; i < rows; ++i) {
        targets[i].R_m      = data[0 * rows + i];
        targets[i].az_deg   = data[1 * rows + i];
        targets[i].v_ms     = data[2 * rows + i];
        targets[i].rcs_dBsm = data[3 * rows + i];
    }
 
    Mat_VarFree(var);
    Mat_Close(matfp);
    std::printf("Loaded: %s  (%d targets)\n", filename.c_str(), rows);
    return targets;
}

// ── Helper: write a scalar double to an open .mat file ───────────────────────
inline void write_scalar(mat_t* matfp, const char* name, double value)
{
    size_t dims[2] = {1, 1};
    matvar_t* var = Mat_VarCreate(name, MAT_C_DOUBLE, MAT_T_DOUBLE,
                                  2, dims, &value, 0);
    Mat_VarWrite(matfp, var, MAT_COMPRESSION_NONE);
    Mat_VarFree(var);
}

// ── Save radarCube (complex 3-D) + peak indices to radar_cube_cpp.mat ────────
// Variables written (match the MATLAB save call in the original .m file):
//   radarCube     — complex double S×C×A  (MATLAB column-major)
//   maxRangeBin   — 1-based (MATLAB convention)
//   maxDopplerBin — 1-based
//   maxAzBin      — 1-based
inline void save_radar_cube_mat(const Array3D& cube,
                                int maxRangeBin,    // 0-based C++ index
                                int maxDopplerBin,
                                int maxAzBin,
                                const std::string& filename,
                                const std::vector<double>& radarCube_dB, 
                                const std::vector<bool>& peaks_2D)
{
    mat_t* matfp = Mat_CreateVer(filename.c_str(), nullptr, MAT_FT_MAT5);
    if (!matfp)
        throw std::runtime_error("Cannot create file: " + filename);

    int S = cube.S, C = cube.C, A = cube.A;

    // Allocate separate Re / Im buffers in MATLAB column-major order
    std::vector<double> re_buf(static_cast<size_t>(S)*C*A);
    std::vector<double> im_buf(static_cast<size_t>(S)*C*A);

    for (int a = 0; a < A; ++a)
        for (int c = 0; c < C; ++c)
            for (int s = 0; s < S; ++s) {
                int ml_idx  = s + c*S + a*S*C;   // MATLAB column-major
                int cpp_idx = s*C*A + c*A + a;    // C++ row-major
                re_buf[ml_idx] = cube.data[cpp_idx].real();
                im_buf[ml_idx] = cube.data[cpp_idx].imag();
            }

    // Write radarCube as complex double
    size_t dims[3] = {static_cast<size_t>(S),
                      static_cast<size_t>(C),
                      static_cast<size_t>(A)};
    mat_complex_split_t cdata = {re_buf.data(), im_buf.data()};
    matvar_t* var = Mat_VarCreate("radarCube", MAT_C_DOUBLE, MAT_T_DOUBLE,
                                  3, dims, &cdata, MAT_F_COMPLEX);
    Mat_VarWrite(matfp, var, MAT_COMPRESSION_NONE);
    Mat_VarFree(var);

    // Write peak indices — convert to 1-based for MATLAB compatibility
    write_scalar(matfp, "maxRangeBin",   static_cast<double>(maxRangeBin   + 1));
    write_scalar(matfp, "maxDopplerBin", static_cast<double>(maxDopplerBin + 1));
    write_scalar(matfp, "maxAzBin",      static_cast<double>(maxAzBin      + 1));

    // --- Write radarCube_dB (real double, S×C×A, column-major) ---
    {
    std::vector<double> dB_ml(static_cast<size_t>(S)*C*A);
    for (int a = 0; a < A; ++a)
        for (int c = 0; c < C; ++c)
            for (int s = 0; s < S; ++s)
                dB_ml[s + c*S + a*S*C] = radarCube_dB[s*C*A + c*A + a];

    size_t dims3[3] = {(size_t)S, (size_t)C, (size_t)A};
    matvar_t* v = Mat_VarCreate("radarCube_dB", MAT_C_DOUBLE, MAT_T_DOUBLE,
                                3, dims3, dB_ml.data(), 0);
    Mat_VarWrite(matfp, v, MAT_COMPRESSION_NONE);
    Mat_VarFree(v);
    }

    // --- Write peaks_2D (uint8 logical, S×C, column-major) ---
    {
    std::vector<uint8_t> p2_ml(static_cast<size_t>(S)*C);
    for (int c = 0; c < C; ++c)
        for (int s = 0; s < S; ++s)
            p2_ml[s + c*S] = peaks_2D[s*C + c];

    size_t dims2[2] = {(size_t)S, (size_t)C};
    matvar_t* v = Mat_VarCreate("peaks_2D", MAT_C_UINT8, MAT_T_UINT8,
                                2, dims2, p2_ml.data(), 0);
    Mat_VarWrite(matfp, v, MAT_COMPRESSION_NONE);
    Mat_VarFree(v);
    }

    Mat_Close(matfp);
    std::printf("Saved: %s\n", filename.c_str());
}
