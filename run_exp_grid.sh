# Run grid Sequential
# ./run.sh grid 1 1 0 0

compiler_opt=3
./run.sh grid 1 1 0 $compiler_opt

# Run grid Parallel
./run.sh grid 2 2 2 $compiler_opt
./run.sh grid 4 4 2 $compiler_opt
./run.sh grid 8 8 2 $compiler_opt
./run.sh grid 16 16 2 $compiler_opt
./run.sh grid 16 32 2 $compiler_opt