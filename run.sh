# https://researchcomputing.princeton.edu/systems/adroit
# Intel Skylake on Adroit: Xeon Gold 6142 (2.6 GHz, 16 cores per socket)
# https://www.intel.com/content/www/us/en/products/sku/120487/intel-xeon-gold-6142-processor-22m-cache-2-60-ghz/specifications.html

# For GPU runs
#shownodes -p gpu
#nvidia-smi
#snodes, shownodes
module load cudatoolkit/12.8
module load intel/2024.2
module load anaconda3/2025.12  # python3 with numpy and matplotlib (jacobi.py, plot.py)

sbatch_folder="sbatch"
out_folder="logs"

#check that we have at least 3 arguments
if [ "$#" -lt 3 ]; then
    echo "Usage: ./run.sh <kernel> <cores> <threads> <kernel_opt> <compiler_opt>"
    echo "Example: ./run.sh matmul 8 8 2 0"
    exit 1
fi

kernel=$1 #matmul, jacobi, grid
cores=$2 #1, 2, 4, 8, 16, 32
threads=$3
# Check if flags are set, if not, set to 0
if [ -z "$4" ]; then
    kernel_opt=2 #default KernelType=2
else
    kernel_opt=$4
fi
if [ -z "$5" ]; then
    compiler_opt=3 #default -O3
else
    compiler_opt=$5
fi

echo "Running $kernel"

# Check if VTune mode
if [ ${kernel:0:1} == "v" ]; then
    vtune=1
    echo "VTune is no longer installed on Adroit; run without the v prefix."; exit 1
    kernel=${kernel:1}
else
    vtune=0
fi
# Check if GPU CUDA normal mode (no Nsight)
if [ ${kernel:0:1} == "c" ]; then
    gpu=1
    gpudebug=0
    kernel=${kernel:1}
else
    gpu=0
fi
# Check if GPU CUDA mode with Nsight
if [ ${kernel:0:1} == "n" ]; then
    gpu=1
    gpudebug=1
    kernel=${kernel:1}
fi
# Check if Python Mode, if the $kernel ends in .py then py=1
if [ ${kernel: -3} == ".py" ]; then
    runner="python3 "
    kernel=${kernel::-3}
else
    runner="./"
fi

# if cores less than 2
if [ $cores -lt 2 ]; then
    echo "Sequential execution, type $cores"
    cores=1
else
    echo "Using cores: $cores"
fi

run_location=0 # 0:SLURM; 2: debug locally

binary="$kernel-C$cores-T$threads-K$kernel_opt-O$compiler_opt"

if [ $gpu -gt 0 ]; then
    # Nvidia Nsight System Debugging. # If $2 is 1 then debug, if $2 not set or 0 then no debug
    if [ -z "$gpudebug" ] || [ "$gpudebug" != "1" ]; then
        runner="./"
        sufix=""
    else
        runner="/usr/local/bin/nsys profile -o $out_folder/ns-$binary -f true "  # system Nsight; the nsys in cudatoolkit/12.8 is an empty placeholder
        sufix=" -lineinfo"
    fi
    echo "Using GPU"
    vtune=0
    compile_cmd="nvcc src/$kernel.cu -o bin/$binary -O$compiler_opt -Xcompiler -fopenmp -lm -lcublas -DKERNEL_OPT=$kernel_opt -DTHREADS=$threads -arch=sm_80 $sufix"
else
    echo "Using CPU"
    if [ $runner == "./" ]; then
        compile_cmd="icx src/${kernel}.c -o bin/$binary -lm -qopenmp -march=skylake-avx512 -DTHREADS=$threads -DKERNEL_OPT=$kernel_opt"

        if [ $vtune -gt 0 ]; then
            compile_cmd="$compile_cmd -g"
        fi

        if [ $compiler_opt -gt 4 ]; then
            compile_cmd="$compile_cmd -O1 -funroll-loops"
        else
            compile_cmd="$compile_cmd -O$compiler_opt" # -qopt-zmm-usage=high -xCOMMON-AVX512"
        fi

    else
        # Just copy the python file to the bin folder
        cp src/${kernel}.py bin/$binary
    fi
fi


echo $compile_cmd;
$compile_cmd

out_file="$out_folder/$binary.log"

# run_location = [ 2:wait; 1:background; 0:SLURM]
if [ $run_location -gt 2 ]; then
    echo "Error: run_location must be 0, 1 or 2"
elif [ $run_location -gt 0 ]; then
    cmd="$binary"
    echo $cmd;
    if [ $run_location -eq 1 ]; then
        ${runner}bin/$binary > $out_file &
    else
        ${runner}bin/$binary > $out_file
    fi
else # SLURM
    slurm_file="SLURM-$binary.log"
    echo "#!/bin/bash"                       > batch.sh
    echo "#SBATCH --nodes=1"                >> batch.sh
    echo "#SBATCH --ntasks=1"               >> batch.sh          # total number of tasks across all nodes
    echo "#SBATCH --time=00:09:00"          >> batch.sh
    #echo "#SBATCH --time=00:00:30"          >> batch.sh
    echo "#SBATCH --output=$sbatch_folder/$slurm_file" >> batch.sh
    echo "#SBATCH --mem-per-cpu=16G" >> batch.sh
    echo "#SBATCH --cpus-per-task=$cores"   >> batch.sh
    echo "#SBATCH --job-name=$binary" >> batch.sh
    echo "#SBATCH --distribution=block:block" >> batch.sh

    if [ $gpu -gt 0 ]; then
        echo "#SBATCH --gres=gpu:nvidia_a100:1" >> batch.sh  # full A100 (108 SMs), not a 3g.20gb MIG slice
        echo "#SBATCH --constraint=a100" >> batch.sh
    else #cpu
        echo "#SBATCH --constraint=skylake" >> batch.sh
        #echo "#SBATCH --gres=gpu:a100:0"        >> batch.sh
    fi

    if [ $vtune -gt 0 ]; then
        echo "module load intel/2024.2" >> batch.sh
        echo "module load cudatoolkit/12.8" >> batch.sh
        cmd="srun vtune –r $out_folder/vt-$binary –collect memory-access -- ${runner}bin/$binary"
        # -collect hotspots
    else
        cmd="srun ${runner}bin/$binary > $out_file"
    fi

    echo $cmd; echo $cmd >> batch.sh;
    sbatch batch.sh;
    name=`whoami`
    squeue -u $name --format="%.18i %.9P %.50j %.8u %.2t %.10M %.6D %R"
    #shownodes -p gpu
fi