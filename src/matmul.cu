#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <omp.h>
#include <assert.h>

// Matrix dimensions
#define M 1024
#define K 131072
#define N (M)

#ifndef THREADS
    #define THREADS 32 // Max THREAD_X is 32 since we have a maximum of 1024 threads total
#endif
#define THREAD_X (THREADS)
#define THREAD_Y (THREAD_X)
#define TOTAL_THREADS (THREAD_X * THREAD_Y)


#define NORMAL_VECTOR 0
#define NORMAL_GRID 1
#define OPTIMIZED 2
#define LIB 3
#ifndef KERNEL_OPT 
    #define KERNEL_OPT 0
#endif

#include "util_gpu.h"
#include "util.h"

// CUDA kernel for matrix multiplication
__global__ void matmul_kernel(double *A, double *B, double *C) {
    // each thread calculates one output element at a time
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;

    // don't allow for improper memory access
    if (row >= M || col >= N){
        return;
    }
    // each thread has its own sum which should help do prevent any data races
    double sum = 0.0;
    // dot product for the row of a and the column of b (matrix multiplcation)
    for (int k = 0; k < K; k++){
        sum += A[row * K + k] * B[k * N + col];
    }
    // each thread writes to a different loaction which should avoid any conflicting writes
    C[row * N + col] = sum;
}

__global__ void matmul_optimized_kernel(double *A, double *B, double *C) {
// FILL IN CODE
}

void matmul_cuda(double *A, double *B, double *C, size_t sizeA, size_t sizeB, size_t sizeC) {
    cublasHandle_t handle; cublasCreate(&handle);

    // Allocate memory on device
    double *d_A, *d_B, *d_C; // Device matrices
    cudaMalloc((void **)&d_A, sizeA);
    cudaMalloc((void **)&d_B, sizeB);
    cudaMalloc((void **)&d_C, sizeC);

    // Copy matrices from host to device
    cudaMemcpy(d_A, A, sizeA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, sizeB, cudaMemcpyHostToDevice);

    #if KERNEL_OPT<LIB
        // DEFINE BLOCK AND GRID SIZE
        #if KERNEL_OPT==NORMAL_VECTOR
            dim3 vectorBlock(TOTAL_THREADS, 1);
            dim3 vectorGrid(N/vectorBlock.x, M/vectorBlock.y);
            printf("NumBlocks: %d\n", vectorGrid.x * vectorGrid.y);
            matmul_kernel<<<vectorGrid, vectorBlock>>>(d_A, d_B, d_C);
        #elif KERNEL_OPT==NORMAL_GRID
            dim3 dimBlock(THREAD_X, THREAD_Y);
            dim3 dimGrid(N/dimBlock.x, M/dimBlock.y);
            printf("NumBlocks: %d\n", dimGrid.x * dimGrid.y);
            matmul_kernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C);
        #elif KERNEL_OPT==OPTIMIZED
            dim3 dimBlock(THREAD_X, THREAD_Y);
            dim3 dimGrid(N/dimBlock.x, M/dimBlock.y);
            printf("NumBlocks: %d\n", dimGrid.x * dimGrid.y);
            matmul_optimized_kernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C);
        #endif
    #elif KERNEL_OPT==LIB
        const double alpha = 1.0f;
        const double beta = 0.0f;
        cublasStatus_t status = cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha, d_A, M, d_B, K, &beta, d_C, M);
        check_status(status);
    #else
        printf("Invalid kernel option\n");
        exit(1);
    #endif
    cudaMemcpy(C, d_C, sizeC, cudaMemcpyDeviceToHost);
    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

// Main function
int main() {
    double *A, *B, *C;
    size_t sizeA = M * K * sizeof(double);
    size_t sizeB = K * N * sizeof(double);
    size_t sizeC = M * N * sizeof(double);
    // Allocate memory on host
    A = (double *)malloc(sizeA);
    B = (double *)malloc(sizeB);
    C = (double *)calloc(M * N, sizeof(double));

    // Initialize matrices A and B
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            #if KERNEL_OPT==3
                A[j * M + i] = (double)((i + j));
            #else
                A[i * K + j] = (double)((i + j));
            #endif
        }
    }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            #if KERNEL_OPT==3
                B[j * K + i] = (double)((i + j + 1));
            #else
                B[i * N + j] = (double)((i + j + 1));
            #endif
        }
    }

    // Perform matrix multiplication on GPU
    clock_t start = clock();
    matmul_cuda(A, B, C, sizeA, sizeB, sizeC);
    clock_t end = clock();
    double time = (double)(end - start) / CLOCKS_PER_SEC;
    printf("Time: %f\n", time);
    compare_matmulf(C);


    // Free host memory
    free(A);
    free(B);
    free(C);

    return 0;
}
