#include <stdio.h>
#include <time.h>
#include <omp.h>
#include <math.h>

// Matrix dimensions
#define M 1024
#define K 131072
#define N (M)

#include "util.h"

#define SEQ 0
#define PAR_BASIC 1
#define PAR_BLOCKED 2
#ifndef KERNEL_OPT 
    #define KERNEL_OPT 0
#endif



void matmul_seq(double * A, double * B, double * C) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < K; k++) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}

#define BLOCK_SIZE 8
void matmul_par(double * A, double * B, double * C) {
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < K; k++) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}

void matmul_par_blocked(double * A, double * B, double * C) {
    int i, j, k, i0, j0, k0;
    #pragma omp parallel for private(j, k, i0, j0, k0)
    for (i = 0; i < M; i += BLOCK_SIZE) {
        for (j = 0; j < N; j += BLOCK_SIZE) {
            for (k = 0; k < K; k += BLOCK_SIZE) {
                // Block multiplication
                for (i0 = i; i0 < i + BLOCK_SIZE && i0 < M; i0++) {
                    for (j0 = j; j0 < j + BLOCK_SIZE && j0 < N; j0++) {
                        for (k0 = k; k0 < k + BLOCK_SIZE && k0 < K; k0++) {
                            C[i0 * N + j0] += A[i0 * K + k0] * B[k0 * N + j0];
                        }
                    }
                }
            }
        }
    }
}


int main() {
    double * A = (double *)malloc(M * K * sizeof(double));
    double * B = (double *)malloc(K * N * sizeof(double));
    double * C = (double *)calloc(M * N, sizeof(double));

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            A[i * K + j] = i + j;
        }
    }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            B[i * N + j] = i + j + 1;
        }
    }

    print_num_threads();
    double start, end, cpu_time_used;
    start = omp_get_wtime();
    #if KERNEL_OPT == SEQ
        matmul_seq(A, B, C);
    #elif KERNEL_OPT == PAR_BASIC
        matmul_par(A, B, C);
    #elif KERNEL_OPT == PAR_BLOCKED
        matmul_par_blocked(A, B, C);
    #else
        printf("Invalid kernel option.\n");
        return 1;
    #endif
    end = omp_get_wtime();
    printf("Took %f seconds.\n", (end-start));

    compare_matmulf(C);
    free(C);

    return 0;
}