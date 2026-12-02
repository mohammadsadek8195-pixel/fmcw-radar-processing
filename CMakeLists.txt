cmake_minimum_required(VERSION 3.18)
project(radar_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Release build flags ───────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

# ── Executable ────────────────────────────────────────────────────────────────
add_executable(radar_cpp
    radar_main.cpp
)

target_include_directories(radar_cpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# ── libmatio (required for .mat file I/O) ─────────────────────────────────────
# Linux:   sudo apt-get install libmatio-dev
# macOS:   brew install libmatio
# Windows: vcpkg install matio  OR  conda install -c conda-forge matio
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(MATIO REQUIRED matio)
    target_include_directories(radar_cpp PRIVATE ${MATIO_INCLUDE_DIRS})
    target_link_libraries(radar_cpp PRIVATE ${MATIO_LIBRARIES})
    target_compile_options(radar_cpp PRIVATE ${MATIO_CFLAGS_OTHER})
else()
    # Fallback: manual path — adjust if pkg-config is not available (Windows)
    find_path(MATIO_INCLUDE_DIR matio.h
              HINTS "C:/vcpkg/installed/x64-windows/include"
                    "/usr/include"
                    "/usr/local/include")
    find_library(MATIO_LIBRARY
              NAMES matio libmatio
              HINTS "C:/vcpkg/installed/x64-windows/lib"
                    "/usr/lib"
                    "/usr/local/lib")
    if(MATIO_INCLUDE_DIR AND MATIO_LIBRARY)
        target_include_directories(radar_cpp PRIVATE ${MATIO_INCLUDE_DIR})
        target_link_libraries(radar_cpp PRIVATE ${MATIO_LIBRARY})
    else()
        message(FATAL_ERROR
            "libmatio not found.\n"
            "  Linux:   sudo apt-get install libmatio-dev\n"
            "  macOS:   brew install libmatio\n"
            "  Windows: vcpkg install matio\n")
    endif()
endif()

# ── Math library (Linux needs -lm explicitly) ─────────────────────────────────
if(UNIX)
    target_link_libraries(radar_cpp PRIVATE m)
endif()

# ── Print build summary ───────────────────────────────────────────────────────
message(STATUS "Build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")


# Optional GPU processor; vendor SDKs and binaries are installed separately.
option(BUILD_GPU "Build the OpenCL/clFFT processor" OFF)
if(BUILD_GPU)
    find_package(OpenCL REQUIRED)
    find_path(CLFFT_INCLUDE_DIR clFFT.h REQUIRED)
    find_library(CLFFT_LIBRARY NAMES clFFT REQUIRED)
    add_executable(radar_fft_gpu radar_fft_gpu.cpp)
    target_include_directories(radar_fft_gpu PRIVATE ${CLFFT_INCLUDE_DIR})
    target_link_libraries(radar_fft_gpu PRIVATE OpenCL::OpenCL ${CLFFT_LIBRARY})
endif()
