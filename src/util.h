
#ifndef M
    #define M 4
#endif
#ifndef N
    #define N 4
#endif

#ifndef HEIGHT
    #define HEIGHT 4
#endif
#ifndef WIDTH
    #define WIDTH 4
#endif

#ifndef THREADS
    #define THREADS 1
#endif

void print_cpu_info_full(){
    FILE* fp = fopen("/proc/cpuinfo", "r");
    if (fp != NULL) {
        char buffer[1024];
        while (fgets(buffer, sizeof(buffer), fp) != NULL) {
            printf("%s", buffer);
        }
        fclose(fp);
    } else {
        printf("Failed to open /proc/cpuinfo\n");
    }
}

void print_cpu_info(){
    FILE* fp = fopen("/proc/cpuinfo", "r");
    if (fp != NULL) {
        char buffer[1024];
        int line_count = 0;
        while (fgets(buffer, sizeof(buffer), fp) != NULL) {
            printf("%s", buffer);
            line_count++;
            if (line_count == 26) {
                break;
            }
        }
        fclose(fp);
    } else {
        printf("Failed to open /proc/cpuinfo\n");
    }
}


int output_grid(double * grid){
    char filename[100]; sprintf(filename, "ref/ref_grid_%dx%d.dat", WIDTH, HEIGHT);
    FILE *file = fopen(filename, "w");
    if (!file) {
        printf("Failed to open file.\n");
        return 1;
    }
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            fprintf(file, "%lf ", grid[i*WIDTH+j]);
        }
        fprintf(file, "\n");
    }
    fclose(file);
    return 0;
}


int compare_grid(double * grid){
    // Compare the result with the golden output
    char filename[100]; sprintf(filename, "ref/ref_grid_%dx%d.dat", WIDTH, HEIGHT);
    FILE *file = fopen(filename, "r");
    if (!file) {
        printf("Failed to open file, creating file\n");
        return output_grid(grid);
    }
    double golden;
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            fscanf(file, "%lf", &golden);
            double value = grid[i*WIDTH+j];
            if (fabs(value - golden) > 1e-6) {
                printf("FAILED at %d, %d, value = %lf, golden = %lf\n", i, j, value, golden);
                fclose(file);
                return 1;
            }
        }
    }
    fclose(file);
    printf("PASSED\n");
    return 0;
}


int output_matmul(int C[M][N]){
    char filename[100]; sprintf(filename, "ref/ref_matmul_%dx%d.dat", M, N);
    FILE *file = fopen(filename, "w");
    if (!file) {
        printf("Failed to open file.\n");
        return 1;
    }
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            fprintf(file, "%d ", C[i][j]);
        }
        fprintf(file, "\n");
    }
    fclose(file);
    return 0;
}

int output_matmulf(double * C){
    char filename[100]; sprintf(filename, "ref/ref_matmulf_%dx%d.dat", M, N);
    FILE *file = fopen(filename, "w");
    if (!file) {
        printf("Failed to open file.\n");
        return 1;
    }
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            // print with 0 decimal places
            fprintf(file, "%.0lf ", C[i*N+j]);
        }
        fprintf(file, "\n");
    }
    fclose(file);
    return 0;
}


int compare_matmul(int C[M][N]){
    // Compare the result with the golden output
    char filename[100]; sprintf(filename, "ref/ref_matmul_%dx%d.dat", M, N);
    FILE *file = fopen(filename, "r");
    if (!file) {
        printf("Failed to open file, creating file\n");
        return output_matmul(C);
    }
    int golden;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            fscanf(file, "%d", &golden);
            if (C[i][j] != golden) {
                printf("FAILED at %d, %d, C = %d, golden = %d\n", i, j, C[i][j], golden);
                fclose(file);
                return 1;
            }
        }
    }
    fclose(file);
    printf("PASSED\n");
    return 0;
}

int compare_matmulf(double *C){
    // Compare the result with the golden output
    char filename[100]; sprintf(filename, "ref/ref_matmulf_%dx%d.dat", M, N);
    FILE *file = fopen(filename, "r");
    if (!file) {
        printf("Failed to open file, creating file\n");
        return output_matmulf(C);
    }
    double golden;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            fscanf(file, "%lf", &golden);
            #if KERNEL_OPT == 3
            double val = C[j*M+i];
            #else
            double val = C[i*N+j];
            #endif
            if (val != golden) {
                printf("FAILED at %d, %d, C = %lf, golden = %lf\n", i, j, val, golden);
                fclose(file);
                return 1;
            }
        }
    }
    fclose(file);
    printf("PASSED\n");
    return 0;
}



int output_jacobi(double x[N]){
    //Output the result to a file
    char filename[100]; sprintf(filename, "ref/ref_jacobi_%d.dat", N);
    FILE *file = fopen(filename, "w");
    if (!file) {
        printf("Failed to open file.\n");
        return 1;
    }
    for (int i = 0; i < N; i++) {
        fprintf(file, "%lf\n", x[i]);
    }
    fclose(file);
    return 0;
}


int compare_jacobi(double x[N]){
    // Compare the result with the golden output
    char filename[100]; sprintf(filename, "ref/ref_jacobi_%d.dat", N);
    FILE *file = fopen(filename, "r");
    if (!file) {
        printf("Failed to open file, creating file\n");
        return output_jacobi(x);
    }
    double golden;
    for (int i = 0; i < N; i++) {
        fscanf(file, "%lf", &golden);
        if (fabs(x[i] - golden) > 1e-6){
            printf("FAILED x[%d] = %f, golden[%d] = %f\n", i, x[i], i, golden);
            fclose(file);
            return 1;
        }
    }
    fclose(file);
    printf("PASSED\n");
    return 0;
}

void print_thread_info(int i, int j) {
    // Get the number of threads only once
    if (i==0 && j==0) {
        int nThreads = omp_get_num_threads();
        int threadID = omp_get_thread_num();
        printf("Thread %d out of %d threads\n", threadID, nThreads);
        fflush(stdout);
    }
}

void print_num_threads() {
    //print_cpu_info();
    int max_threads = omp_get_max_threads();
    printf("Allocated Cores: %d\n", max_threads);
    printf("Num Threads: %d\n", THREADS);
    omp_set_num_threads(THREADS);
    fflush(stdout);
}