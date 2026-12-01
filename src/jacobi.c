#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h> // AVX2 intrinsics

#define N 40000
#define MAX_ITER 100
#define EPSILON 1e-10

#ifndef THREADS
    #define THREADS 1
#endif
#include "util.h"

#define SEQ 0
#define PAR 2
#ifndef KERNEL_OPT 
    #define KERNEL_OPT 0
#endif

void jacobi(double a[N][N], double b[N], double x[N]) {
    double temp_x[N];
    double norm;

    for (int i = 0; i < N; i++) {
        x[i] = 0.0; // Initial guess
    }

    for (int iter = 0; iter < MAX_ITER; iter++) {
        for (int i = 0; i < N; i++) {
            temp_x[i] = b[i];
            for (int j = 0; j < N; j++) {
                if (i != j) {
                    temp_x[i] -= a[i][j] * x[j];
                }
            }
            temp_x[i] /= a[i][i];
        }

        norm = 0.0;
        for (int i = 0; i < N; i++) {
            double diff = temp_x[i] - x[i];
            norm += diff * diff;
            x[i] = temp_x[i];
        }

        if (sqrt(norm) < EPSILON) {
            printf("Converged after %d iterations.\n", iter);
            return;
        }
    }
    printf("Max iterations reached without convergence.\n");
}



void jacobi_par(double a[N][N], double b[N], double x[N]) {
    double temp_x[N];
    double norm;

    // Initial guess
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        x[i] = 0.0;
    }

    for (int iter = 0; iter < MAX_ITER; iter++) {
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            double sum = b[i];
            for (int j = 0; j < N; j++) {
                if (i != j) {
                    sum -= a[i][j] * x[j];
                }
            }
            temp_x[i] = sum / a[i][i];
        }

        norm = 0.0;
        #pragma omp parallel for reduction(+:norm)
        for (int i = 0; i < N; i++) {
            double diff = temp_x[i] - x[i];
            norm += diff * diff;
            x[i] = temp_x[i];
        }

        if (sqrt(norm) < EPSILON) {
            printf("Converged after %d iterations.\n", iter);
            return;
        }
    }
    printf("Max iterations reached without convergence.\n");
}

double hsum256_pd(__m256d v) {
    // High and low parts of the vector are added together
    __m256d hadd = _mm256_hadd_pd(v, v);
    // Extract the high 128 bits of the result
    __m128d high128 = _mm256_extractf128_pd(hadd, 1);
    // Add the high 128-bit sum to the low 128-bit sum
    __m128d sum128 = _mm_add_pd(high128, _mm256_castpd256_pd128(hadd));
    // Store the result back to a scalar double
    return _mm_cvtsd_f64(sum128);
}

void jacobi_vec(double a[N][N], double b[N], double x[N]) {
    double temp_x[N];
    double norm;

    // Initial guess
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        x[i] = 0.0;
    }

    for (int iter = 0; iter < MAX_ITER; iter++) {
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            double sum = b[i];
            __m256d sum_vec = _mm256_setzero_pd(); // Initialize vectorized sum to zero

            for (int j = 0; j < N; j += 4) {
                __m256d a_vec = _mm256_loadu_pd(&a[i][j]); // Load 4 consecutive a[i][j]
                __m256d x_vec = _mm256_loadu_pd(&x[j]); // Load 4 consecutive x[j]

                // Multiply and subtract, accumulating in sum_vec
                sum_vec = _mm256_fmadd_pd(a_vec, x_vec, sum_vec);
            }

            // Reduce sum_vec to a single double value
            sum -= hsum256_pd(sum_vec); // Use the horizontal sum function from previous discussion
            sum += a[i][i] * x[i]; // Add the diagonal element back

            temp_x[i] = sum / a[i][i];
        }

        norm = 0.0;
        #pragma omp parallel for reduction(+:norm)
        for (int i = 0; i < N; i += 4) {
            __m256d temp_x_vec = _mm256_loadu_pd(&temp_x[i]);
            __m256d x_vec = _mm256_loadu_pd(&x[i]);

            __m256d diff_vec = _mm256_sub_pd(temp_x_vec, x_vec);
            __m256d norm_vec = _mm256_mul_pd(diff_vec, diff_vec); // diff * diff

            norm += hsum256_pd(norm_vec); // Accumulate in norm

            _mm256_storeu_pd(&x[i], temp_x_vec); // Store the updated x[i]
        }

        if (sqrt(norm) < EPSILON) {
            printf("Converged after %d iterations.\n", iter);
            return;
        }
    }
    printf("Max iterations reached without convergence.\n");
}


int main() {
    // Example matrices. In a real scenario, these would be filled with your data.
    double (*a)[N] = malloc(sizeof(double[N][N]));
    double b[N];
    double x[N]; // Solution vector

    for (int i = 0; i < N; i++) {
        b[i] = i;
        for (int j = 0; j < N; j++) {
            if (i == j)
                a[i][j] = 1.0 + N;
            else
                a[i][j] = 1.0 / (i + j + 1);
        }
    }


    print_num_threads();
    // Measure runtime
    double start, end, cpu_time_used;
    start = omp_get_wtime();
    #if KERNEL_OPT == SEQ
        jacobi(a, b, x);
    #elif KERNEL_OPT == PAR
        jacobi_par(a, b, x);
    #else
        printf("Invalid kernel option\n");
        return 1;
    #endif
    end = omp_get_wtime();
    printf("Took %f seconds.\n", (end-start));

    compare_jacobi(x);

    free(a);
    return 0;
}
