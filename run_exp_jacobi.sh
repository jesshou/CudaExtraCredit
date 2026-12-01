# Run jacobi Sequential
# ./run.sh jacobi 1 1 0 0

compiler_opt=3

# Run jacobi Sequential
./run.sh jacobi 1 1 0 $compiler_opt

# Jacobi Sequential With VTune
#./run.sh vjacobi 1 1 0 $compiler_opt

# Jacobi in Python
#./run.sh jacobi.py 1 1 0 0

# Jacobi in Python with VTune
#./run.sh vjacobi 1 1 0 0


# Run jacobi Parallel
./run.sh jacobi 2 2 2 $compiler_opt
./run.sh jacobi 4 4 2 $compiler_opt
./run.sh jacobi 8 8 2 $compiler_opt
./run.sh jacobi 16 16 2 $compiler_opt
./run.sh jacobi 16 32 2 $compiler_opt