using namespace std;
#include <iomanip>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
// #include <cusparse_v2.h>

void check_status(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        if (status == CUBLAS_STATUS_NOT_INITIALIZED) {
            printf("CUBLAS library not initialized.\n");
        } else if (status == CUBLAS_STATUS_ALLOC_FAILED) {
            printf("Resource allocation failed.\n");
        } else if (status == CUBLAS_STATUS_INVALID_VALUE) {
            printf("Invalid value encountered.\n");
        } else if (status == CUBLAS_STATUS_ARCH_MISMATCH) {
            printf("Architecture mismatch, not supported on this GPU.\n");
        } else if (status == CUBLAS_STATUS_EXECUTION_FAILED) {
            printf("Execution failed.\n");
        } else if (status == CUBLAS_STATUS_INTERNAL_ERROR) {
            printf("Internal error.\n");
        } else {
            printf("An unspecified error occurred.\n");
        }
    }
}

void print_time(double elapsed, int ITER) {
    double cpu_time_used = elapsed / CLOCKS_PER_SEC;
    cpu_time_used *= 1000; // Convert to ms
    printf("Time taken (ms): %.1f\n", cpu_time_used);
    printf("Time per iteration (ms): %.3f\n", cpu_time_used / ITER);
    printf("Time per iteration (ns): %.0f\n", cpu_time_used * 1000000 / ITER);
    return;
}

void checkCudaError(cudaError_t err, const char* message) {
    if (err != cudaSuccess) {
        cerr << "Error: " << message << " - " << cudaGetErrorString(err) << endl;
        exit(EXIT_FAILURE);
    }
}

int check_gpu_properties(){
    cudaDeviceProp deviceProp;
    int deviceCount;

    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    checkCudaError(err, "Getting device count");

    if (deviceCount == 0) {
        cout << "No CUDA capable devices found." << endl;
        return -1;
    }

    cout << "Number of CUDA capable devices: " << deviceCount << endl;

    int index = 0;
    while (index < deviceCount) {
        err = cudaGetDeviceProperties(&deviceProp, index); // Query the first GPU
        checkCudaError(err, "Getting device properties");
        if (deviceProp.warpSize >= 0){
            cout << "Index: " << index << endl;
            cout << "Device Name: " << deviceProp.name << endl;
            if (deviceProp.integrated) {
                cout << "Integrated" << endl;
            } else {
                cout << "Discrete" << endl;
            }
            cout << "Total Global Memory: " << deviceProp.totalGlobalMem / (1024 * 1024) << " MB" << endl;
            cout << "Shared Memory per Block: " << deviceProp.sharedMemPerBlock / 1024 << " KB" << endl;
            cout << "Max Threads per Block: " << deviceProp.maxThreadsPerBlock << endl;
            cout << "Max Grid Size: (" << deviceProp.maxGridSize[0] << ", " << deviceProp.maxGridSize[1] << ", " << deviceProp.maxGridSize[2] << ")" << endl;
            cout << "Warp Size: " << deviceProp.warpSize << endl << endl;

            double clock_rate_mhz = deviceProp.clockRate / 1e3;
            cout << "Compute Clock Rate: " << clock_rate_mhz << " MHz" << endl;
            cout << "Memory Clock Rate: " << deviceProp.memoryClockRate / 1e3 << " MHz" << endl;
            cout << "Memory Bus Width: " << deviceProp.memoryBusWidth << " bits\n" << endl << endl;

            int numCudaCoresPerSM = 0; // You need to set this based on the compute capability
            // For example, for Ampere:
            if(deviceProp.major == 8) {numCudaCoresPerSM = 128;}
            else numCudaCoresPerSM = 64;

            int numSMs = deviceProp.multiProcessorCount;
            int maxThreadsPerSM = deviceProp.maxThreadsPerMultiProcessor;
            cout << "Number of SMs (Streaming Multiprocessors): " << numSMs << endl;
            cout << "Cuda cores per SM: " << numCudaCoresPerSM << endl;
            cout << "Max Sw threads per SM: " << maxThreadsPerSM << endl << endl;

            int totalCudaCores = numSMs * numCudaCoresPerSM;
            cout << "Total Hw cores: " << totalCudaCores << endl;
            double gflops = (totalCudaCores * clock_rate_mhz * 2) / 1e3;
            cout << "Peak GFLOPS: " << fixed << setprecision(1) << gflops << endl << endl;
        }
        index++;
    }
    return 0;
}