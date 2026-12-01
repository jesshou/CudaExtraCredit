
# Run Matmul Sequential
./run.sh matmul 1 1 0 0

compiler_opt=3
# Run Matmul Sequential
./run.sh matmul 1 1 0 $compiler_opt

# Run Matmul Sequential Blocked
./run.sh matmul 1 1 1 $compiler_opt

# Run Matmul Parallel 2 Non-blocked
./run.sh matmul 2 2 2 $compiler_opt

# Run Matmul Parallel Blocked
./run.sh matmul 2 2 3 $compiler_opt
./run.sh matmul 4 4 3 $compiler_opt
./run.sh matmul 8 8 3 $compiler_opt
./run.sh matmul 16 16 3 $compiler_opt
./run.sh matmul 16 32 3 $compiler_opt