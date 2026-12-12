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
// We used one d thread blocks and a single GPU thread in each of the matrix rows
__global__ void jacobi_kernel(double *a, double *b, double *x, double *new_x, double *norm, int n)
{
    // calculating threadIndex, which should tell us which row in the matrix it is
    int threadIndex = blockDim.x * blockIdx.x + threadIdx.x;
    // the threads are zero indexed, so i gotta mke sure that they are valid
    // with 256*157 (this is for the THREADS = 16 experiment) being 40,192 launched threads, there are 192 excess threads that are checked here
    // Should prevent excess threads form accessing memory outside of the arrays
    if (threadIndex >= n) {
        return;
    }
    double jacobianSum = b[threadIndex];
    // Column calculations can happen sequentially with one thread assigned to each row. 
    // A different approach could be assigning more than one thread per row, but we would have to combine their
    // individual results a different way. This would cause more demand for snychronization and coordination with the calculations.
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

// Based on N being 40,000, we have 40,000 row calculations with 256 threads per block 
//each row caclulation is independent within an iteration allowing for all 40k to be cacluated concurrently
// 157 blocks are needed for the 256 threads in each block to total to the >= 40,000 calculations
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
    // With each of the rows parallelized, only one dimension is needed for each thread. 
    // Using 1d blocks makes the thread and row mapping much simpler. 
    dim3 dimBlock(TOTAL_THREADS, 1, 1);
    int numBlocks = (N + TOTAL_THREADS - 1) / TOTAL_THREADS;
    dim3 dimGrid(numBlocks, 1, 1);
    int norm_len = N;


    printf("NumBlocks: %d\n", numBlocks);

    // each of the iterations here are dependent on the previous ones, so we won't be able to parallelize this
    for (int iter = 0; iter < MAX_ITER; iter++) {
        jacobi_kernel<<<dimGrid, dimBlock>>>(d_a, d_b, d_x, d_new_x, d_norm, N);

        // making sure the current kernel completed before convergence calc
        cudaMemcpy(norm, d_norm, size_vector, cudaMemcpyDeviceToHost);
        double sum = 0.0;
        for (int i = 0; i < norm_len; i++) {
            sum += norm[i];
        }
        double margin = sqrt(sum);
        // swap the pointers so that the new result can be input for the folllowing iteration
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
