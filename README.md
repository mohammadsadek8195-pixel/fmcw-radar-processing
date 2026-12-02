# FMCW Radar Processing

An academic radar project comparing MATLAB, Python and C++ processing, with an OpenCL/clFFT implementation of the three-dimensional FFT pipeline.

The source simulates target returns and processes range, Doppler and azimuth dimensions. The project includes windowing, angle processing and target-detection routines in the reference implementations. The GPU program concentrates on signal generation and FFT processing; it is not a full port of every detection stage.

## Source map

| Files | Purpose |
| --- | --- |
| `range_doppler_azimuth_noise_FN.m` | MATLAB reference simulation and processing |
| `range_doppler_azimuth_noise_FN.py` | Python reference simulation and processing |
| `radar_main.cpp`, `radar_defs.h`, `fft_cheb.h`, `mat_io.h` | C++ CPU reference and MAT-file I/O |
| `radar_fft_gpu.cpp` | OpenCL/clFFT GPU implementation |
| `check_gpu.cpp` | OpenCL device query |
| `compare_radar.py`, `comparing_radar.m` | Cross-platform result inspection |
| `plotGPU_Results.py` | GPU output visualization |
| `radar_targets.csv`, `radar_targets.mat` | Supplied target scenario |

## Python reference

```bash
pip install -r requirements.txt
python range_doppler_azimuth_noise_FN.py
```

The script uses the supplied target MAT file. If `noise_data.mat` is absent, it creates fallback noise. Matching random seeds across different libraries does not guarantee identical samples. Use the same exported noise array when comparing implementations numerically.

## C++ build

The CPU executable requires C++17, CMake and libmatio:

```bash
cmake -S . -B build
cmake --build build --config Release
```

Run the CPU executable from this directory with `noise_data.mat` and `radar_targets.mat` present. The original shared noise array is excluded from Git along with generated radar cubes.

For GPU processing, install OpenCL and clFFT separately and enable `-DBUILD_GPU=ON`. Supply their include/library paths through CMake if they are not discoverable. `radar_fft_gpu` accepts an optional directory containing `radar_targets.csv`; it writes `radar_results.bin` there. The default is the working directory.

## Validation status

Source files and paths were reviewed during this cleanup. MATLAB execution, C++ compilation and GPU numerical equivalence have not been rerun. No speedup, detection accuracy or hardware-validation claim is made from the source alone.
