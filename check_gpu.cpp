#define CL_TARGET_OPENCL_VERSION 300
#include <iostream>
#include <CL/cl.h>
#include <clFFT.h> 

int main() {
    // 1. Setup GPU
    cl_platform_id platform;
    clGetPlatformIDs(1, &platform, NULL);
    cl_device_id device;
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, NULL);
    cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, NULL, NULL);

    // 2. Setup clFFT (The AMD Library)
    clfftSetupData fftSetup;
    clfftInitSetupData(&fftSetup);
    clfftSetup(&fftSetup);
    std::cout << "AMD clFFT Library Initialized!" << std::endl;

    // 3. Create a Plan (Preparing the GPU for Radar FFTs)
    size_t fftSize = 512; 
    clfftPlanHandle planHandle;
    clfftCreateDefaultPlan(&planHandle, context, CLFFT_1D, &fftSize);
    clfftBakePlan(planHandle, 1, &queue, NULL, NULL);
    
    std::cout << "Radar FFT Plan Baked and Ready for AMD Platform." << std::endl;

    // Cleanup
    clfftDestroyPlan(&planHandle);
    clfftTeardown();
    return 0;
}
    return 0;
}