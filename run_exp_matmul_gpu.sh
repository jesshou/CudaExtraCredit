# Run GEMM Kernel from cuBLAS library (no need to specify threads, it will dynamically make best use of the GPU)
# This is the fastest implementation, i.e., the closest we can get to this performance the better!!!
./run.sh cmatmul 1 1 3

# Run Matmul with a 1D array of threads (16^2 = 256 threads in a vector)
./run.sh cmatmul 1 16 0

# Run Matmul with a 2D array of threads (16x16 in a block)
./run.sh cmatmul 1 16 1

# Run Matmul optimized with shared memory, 2D array of threads (16x16 in a block)
./run.sh cmatmul 1 16 2

# Study block thread size effect on performance on your optimized kernel (2)
./run.sh cmatmul 1 2 2
./run.sh cmatmul 1 4 2
./run.sh cmatmul 1 8 2
#./run.sh cmatmul 1 16 2
./run.sh cmatmul 1 32 2