#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

//#define WIDTH 2500
#define WIDTH 2048
#define HEIGHT (WIDTH)
#define CONVERGENCE_THRESHOLD 0.05

#ifndef THREADS
    #define THREADS 1
#endif
#include "util.h"

#define SEQ 0
#define PAR 2
#ifndef KERNEL_OPT 
    #define KERNEL_OPT 0
#endif

double calc_new_value(double current, double north, double south, double east, double west) {
    return 0.20 * (current + north + south + east + west);
}

void init_grid(double grid[HEIGHT][WIDTH]) {
    // Set the entire grid to 10°C first.
    for (int i = 1; i < HEIGHT-1; i++) {
        for (int j = 1; j < WIDTH-1; j++) grid[i][j] = 10.0f;
    }
    for (int j = 0; j < WIDTH; j++) grid[0][j] = 150.0f; // Set the top row to 150°C.
    for (int j = 0; j < WIDTH; j++) grid[HEIGHT-1][j] = 150.0f; // Set the bottom row to 150°C.
    for (int i = 0; i < HEIGHT; i++) grid[i][0] = 70.0f; // Set the left column to 70°C.
    for (int i = 0; i < HEIGHT; i++) grid[i][WIDTH-1] = 70.0f; // Set the right column to 70°C.
}

int grid_kernel(double grid[HEIGHT][WIDTH], double temporal_grid[HEIGHT][WIDTH]) {
    int iterations = 0;
    int converged = 0;
    while (converged == 0) {
        double max_diff = 0;
        for (int i = 1; i < HEIGHT-1; i++) {
            for (int j = 1; j < WIDTH-1; j++) {
                temporal_grid[i][j] = calc_new_value(grid[i][j], grid[i-1][j], grid[i+1][j], grid[i][j+1], grid[i][j-1]);
                double diff = fabs(temporal_grid[i][j] - grid[i][j]);
                if (diff > max_diff) max_diff = diff;
            }
        }
        for (int i = 1; i < HEIGHT-1; i++) {
            for (int j = 1; j < WIDTH-1; j++) {
                grid[i][j] = temporal_grid[i][j];
            }
        }
        converged = (max_diff < CONVERGENCE_THRESHOLD);
        iterations++;
        //printf("Iteration %d\n", iterations);
    }
    return iterations;
}

int grid_kernel_par(double grid[HEIGHT][WIDTH], double temporal_grid[HEIGHT][WIDTH]) {
    int iterations = 0;
    int converged = 0;
    while (converged == 0) {
        double max_diff = 0;
        #pragma omp parallel for collapse(2) reduction(max:max_diff)
        for (int i = 1; i < HEIGHT-1; i++) {
            for (int j = 1; j < WIDTH-1; j++) {
                temporal_grid[i][j] = calc_new_value(grid[i][j], grid[i-1][j], grid[i+1][j], grid[i][j+1], grid[i][j-1]);
                double diff = fabs(temporal_grid[i][j] - grid[i][j]);
                if (diff > max_diff) max_diff = diff;
            }
        }
        #pragma omp parallel for collapse(2)
        for (int i = 1; i < HEIGHT-1; i++) {
            for (int j = 1; j < WIDTH-1; j++) {
                grid[i][j] = temporal_grid[i][j];
            }
        }
        converged = (max_diff < CONVERGENCE_THRESHOLD);
        iterations++;
    }
    return iterations;
}


int main() {
    double (*grid)[WIDTH] = malloc(sizeof(double[HEIGHT][WIDTH]));
    double (*temporal_grid)[WIDTH] = malloc(sizeof(double[HEIGHT][WIDTH]));
    int iterations = 0;
    if (!grid || !temporal_grid) {
        printf("Memory allocation failed.\n");
        return 1;
    }
    init_grid(grid);

    print_num_threads();
    // Measure runtime
    double start, end, cpu_time_used;
    start = omp_get_wtime();
    #if KERNEL_OPT == SEQ
        iterations = grid_kernel(grid, temporal_grid);
    #elif KERNEL_OPT == PAR
        iterations = grid_kernel_par(grid, temporal_grid);
    #endif
    end = omp_get_wtime();
    printf("Took %f seconds.\n", (end-start));
    printf("Convergence achieved after %d iterations.\n", iterations);

    double * grid_ptr = (double *)grid;
    compare_grid(grid_ptr);
    free(grid);
    free(temporal_grid);
    return 0;
}