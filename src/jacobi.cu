#include <stdio.h>
#include <cuda.h>
#include <math.h>
#include <cuda_runtime.h>
#include <omp.h>

#define N 40000
#define MAX_ITER 100
#define EPSILON 1e-10

#ifndef THREADS    // Theads per dimension
#define THREADS 32 // Max THREAD_X is 32 since we have a maximum of 1024 threads total
#endif
#define THREAD_X (THREADS)
#define THREAD_Y (THREAD_X)
#define TOTAL_THREADS (THREAD_X * THREAD_Y)

#include "util.h"

// CUDA kernel for the Jacobi iteration
__global__ void jacobi_kernel(double *a, double *b, double *x, double *new_x, double *norm, int n)
{
    // trying to identify the thread by a single coordinate for the 2 dimensional array
    int threadIndex = blockDim.x * blockIdx.x + threadIdx.x;
    // the threads are zero indexed, so i gotta mke sure that they are valid
    if (threadIndex >= n) {
        return;
    }
    double jacobianSum = b[threadIndex];
    for (int j = 0; j < n; j++)
    {
        if (j != threadIndex)
        {
                jacobianSum -= a[threadIndex * n + j] * x[j];
        }
    }
    new_x[threadIndex] = jacobianSum / (a[threadIndex * n + threadIndex]);
    //find the difference between the old and new
    double difference = x[threadIndex] - new_x[threadIndex];
    norm[threadIndex] = difference * difference;
}

void jacobi_cuda(double *a, double *b, double *x)
{
    double *d_a, *d_b, *d_x, *d_new_x, *d_norm;
    double *norm, *temp_x;
    size_t size = N * N * sizeof(double);
    size_t size_vector = N * sizeof(double);
    norm = (double *)malloc(size_vector);

    cudaError_t status = cudaMalloc(&d_a, size);
    if (status != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(status));
        printf("cudaMalloc for d_a failed\n");
        exit(1);
    }

    cudaMalloc(&d_b, size_vector);
    cudaMalloc(&d_x, size_vector);
    cudaMalloc(&d_new_x, size_vector);

    cudaMalloc(&d_norm, size_vector);

    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size_vector, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x, size_vector, cudaMemcpyHostToDevice);

    // DEFINE BLOCK SIZE & SHAPE, AND GRID SIZE
    // FILL IN!
    // trying to make it one dimensional approach, allos me to conceptualize it better
    dim3 dimBlock(TOTAL_THREADS, 1, 1);
    int numBlocks = (N + TOTAL_THREADS - 1) / TOTAL_THREADS;
    dim3 dimGrid(numBlocks, 1, 1);
    int norm_len = N;


    printf("NumBlocks: %d\n", numBlocks);

    for (int iter = 0; iter < MAX_ITER; iter++) {
        jacobi_kernel<<<dimGrid, dimBlock>>>(d_a, d_b, d_x, d_new_x, d_norm, N);

        cudaMemcpy(norm, d_norm, size_vector, cudaMemcpyDeviceToHost);
        double sum = 0.0;
        for (int i = 0; i < norm_len; i++) {
            sum += norm[i];
        }
        double margin = sqrt(sum);
        temp_x = d_x;
        d_x = d_new_x;
        d_new_x = temp_x;
        if (margin < EPSILON) {
            printf("Converged after %d iterations.\n", iter + 1);
            break;
        }
    }

    cudaMemcpy(x, d_x, size_vector, cudaMemcpyDeviceToHost);
    free(norm);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_x);
    cudaFree(d_new_x);
    cudaFree(d_norm);
}

int main()
{
    double *a, *b, *x;

    // Allocate memory on the host
    a = (double *)malloc(N * N * sizeof(double));
    b = (double *)malloc(N * sizeof(double));
    x = (double *)malloc(N * sizeof(double));
    // Initialize matrix 'a' to make it diagonally dominant
    for (int i = 0; i < N; i++)
    {
        b[i] = i;
        x[i] = 0.0;
        for (int j = 0; j < N; j++)
        {
            if (i == j)
                a[i * N + j] = 1.0 + N; // Make diagonal elements significantly larger
            else
                a[i * N + j] = 1.0 / (i + j + 1); // Other elements as before
        }
    }

    // Call the CUDA Jacobi function
    clock_t start = clock();
    jacobi_cuda(a, b, x);
    clock_t end = clock();
    double time = (double)(end - start) / CLOCKS_PER_SEC;
    printf("Time: %f\n", time);
    compare_jacobi(x);

    // Free host memory
    free(a);
    free(b);
    free(x);

    return 0;
}
