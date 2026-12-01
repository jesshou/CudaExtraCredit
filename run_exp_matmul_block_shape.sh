
# Study block thread size effect on performance on the normal kernel
./run.sh cmatmul 1 2 0
./run.sh cmatmul 1 2 1
./run.sh cmatmul 1 4 0
./run.sh cmatmul 1 4 1
./run.sh cmatmul 1 8 0
./run.sh cmatmul 1 8 1
./run.sh cmatmul 1 16 0
./run.sh cmatmul 1 16 1
./run.sh cmatmul 1 32 0
./run.sh cmatmul 1 32 1