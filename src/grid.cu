#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <omp.h>

#define WIDTH 2500
#define HEIGHT (WIDTH)
#define CONVERGENCE_THRESHOLD 0.05

#ifndef THREADS
    #define THREADS 32 // Max THREAD_X is 32 since we have a maximum of 1024 threads total
#endif
#define THREAD_X (THREADS)
#define THREAD_Y (THREAD_X)
#define TOTAL_THREADS (THREAD_X * THREAD_Y)

#include "util.h"

// A. What is your parallelization strategy?
// I used two arrays, one to store the old values and another to store the new values to be updated. 
// This is the best way because it keeps the old and new values separate so that new values aren’t being 
// calculated by values in the same iteration. All cells can then be computed in parallel without race conditions.

// B. Are there data races?
// There could be a race condition if only one array was used. That is why we 
// have two arrays, grid (which threads read from) and tempGrid (which threads write to). See Line 50
// 
// Additionally, recomputing the max difference for convergence would race if every thread updated one global variable. 
// Thus, each block writes its own local max, waits for synchronization, and then the host takes the final 
// max out of all the blocks. See Line 64


__device__ double calc_new_value(double current, double north, double south, double east, double west) {
    return 0.20 * (current + north + south + east + west);
}

__global__ void updateGridKernel(double *grid, double *tempGrid, int width, int height, double *blockMaxDiff) {
    double diff = 0.0;

    // calculate the global thread coordinate
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // check boundary condition
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        // convert coordinates to 1D array
        int index = y * width + x;

        // Addresses first race condition
        // calculate new value from old value
        double newValue = calc_new_value(grid[index],
                        grid[index - width],
                        grid[index + width],
                        grid[index + 1],
                        grid[index - 1]);

        tempGrid[index] = newValue;

        // calculate difference
        diff = fabs(newValue - grid[index]);
    }

    // Addresses second race condition
    // create shared memory
    __shared__ double sharedDiff[TOTAL_THREADS];

    // determine local thread coordinate
    int local = threadIdx.y * blockDim.x + threadIdx.x;
    
    // update shared memory
    sharedDiff[local] = diff;
    __syncthreads();

    // compare each block
    for (int i = TOTAL_THREADS / 2; i > 0; i /= 2) {
        if (local < i) {
            if (sharedDiff[local + i] > sharedDiff[local]) {
                sharedDiff[local] = sharedDiff[local + i];
            }
        }
        __syncthreads();
    }

    // update maximum difference
    if (local == 0) {
        int blockId = blockIdx.y * gridDim.x + blockIdx.x;

        blockMaxDiff[blockId] = sharedDiff[0];
    }
}

void init_grid(double * grid, double * tempGrid) {
    // Set the entire grid to 10°C first.
    for (int i = 1; i < HEIGHT-1; i++) {
        for (int j = 1; j < WIDTH-1; j++) grid[i * WIDTH + j] = 10.0f;
    }
    for (int j = 0; j < WIDTH; j++) {grid[j] = 150.0f; tempGrid[j] = 150.0f;} // Set the top row to 150°C.
    for (int j = 0; j < WIDTH; j++) {grid[(HEIGHT-1)*WIDTH + j] = 150.0f; tempGrid[(HEIGHT-1)*WIDTH + j] = 150.0f;} // Set the bottom row to 150°C.
    for (int i = 0; i < HEIGHT; i++) {grid[i*WIDTH] = 70.0f; tempGrid[i*WIDTH] = 70.0f;} // Set the left column to 70°C.
    for (int i = 0; i < HEIGHT; i++) {grid[i*WIDTH + WIDTH-1] = 70.0f; tempGrid[i*WIDTH + WIDTH-1] = 70.0f;} // Set the right column to 70°C.
}

int grid_cuda(double * grid, double * tempGrid) {
    double *d_grid, *d_tempGrid, *d_blockMaxDiff;
    size_t size = WIDTH * HEIGHT * sizeof(double);
    // Allocate memory on device
    cudaMalloc(&d_grid, size);
    cudaMalloc(&d_tempGrid, size);
    // Copy grid to device
    cudaMemcpy(d_grid, grid, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tempGrid, tempGrid, size, cudaMemcpyHostToDevice);

    dim3 blockSize(THREAD_X, THREAD_Y); // Keep it Square!

    // number of blocks = ceil(total threads needed / threads per block)
    int blocksRequiredX = (WIDTH + THREAD_X - 1) / THREAD_X;
    int blocksRequiredY = (HEIGHT + THREAD_Y - 1) / THREAD_Y;
    dim3 numBlocks(blocksRequiredX, blocksRequiredY);
    
    int total_blocks = numBlocks.x * numBlocks.y;
    printf("NumBlocks: %d\n", total_blocks);
    
    // Allocate memory for block-wise maximum differences
    // signature: cudaError_t cudaMalloc(void **devPtr, size_t size)
    size_t diffSize = total_blocks * sizeof(double);
    cudaMalloc(&d_blockMaxDiff, diffSize);

    double * hostBlockMaxDiff = (double *)malloc(total_blocks * sizeof(double));
    double hostMaxDiff;
    int iterations = 0;
    do {
        // Launch the kernel
        updateGridKernel<<<numBlocks, blockSize>>>(d_grid, d_tempGrid, WIDTH, HEIGHT, d_blockMaxDiff);
        cudaDeviceSynchronize(); // Wait for the kernel to finish

        // Copy the block-wise maxDiff values back to the host
        // signature: cudaMemcpy(destination, source, numBytes, direction);
        cudaMemcpy(hostBlockMaxDiff, d_blockMaxDiff, diffSize, cudaMemcpyDeviceToHost);

        // Calculate the global maxDiff on the host side
        hostMaxDiff = 0.0;
        for (int i = 0; i < total_blocks; i++) {
            if (hostBlockMaxDiff[i] > hostMaxDiff) {
                hostMaxDiff = hostBlockMaxDiff[i];
            }
        }

        // Swap the pointers of d_grid and d_tempGrid for the next iteration
        double* swap = d_grid; d_grid = d_tempGrid; d_tempGrid = swap;
        iterations++;
        //printf("Iteration %d: maxDiff = %f\n", iterations, hostMaxDiff);
    } while (hostMaxDiff >= CONVERGENCE_THRESHOLD);

    // Copy grid back to host
    cudaMemcpy(grid, d_grid, size, cudaMemcpyDeviceToHost);
    
    // Free device memory
    cudaFree(d_grid);
    cudaFree(d_tempGrid);
    cudaFree(d_blockMaxDiff);

    // Free host memory
    free(hostBlockMaxDiff);
    return iterations;
}

int main() {
    double * grid = (double *)malloc(WIDTH * HEIGHT * sizeof(double));
    double * tempGrid = (double *)malloc(WIDTH * HEIGHT * sizeof(double));
    init_grid(grid,tempGrid);

    // Call the CUDA Jacobi function
    clock_t start = clock();
    int iterations = grid_cuda(grid, tempGrid);
    clock_t end = clock();
    double time = (double)(end - start) / CLOCKS_PER_SEC;
    printf("Time: %f\n", time);
    printf("Convergence achieved after %d iterations.\n", iterations);

    compare_grid(grid);

    // Free memory
    free(grid);
    free(tempGrid);
    return 0;
}
