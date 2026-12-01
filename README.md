# Extra Credit
# Done by Jessica Hou, Anish Kataria, and James Hammers
Add these to your .bashrc

                module load cudatoolkit/12.8 intel/2024.2 anaconda3/2025.12

# Run Script

We have prepared a script that runs the different workloads on Adroit’s cluster (https://researchcomputing.princeton.edu/systems/adroit), to run on the NVIDIA GPU. 
Familiarize yourself with the code inside run.sh. Use the script to run your workloads:

                ./run.sh [g]<kernel_name> <cores> <thread_block_dimension> <kernel_option>
                Example:  ./run.sh  gmatmul  1  16  1

                <kernel> selects the kernel (grid, jacobi, matmul). If you prepend "c", it will run using CUDA GPU, e.g., cmatmul. Prepend "n" to run on GPU and also output the report for Nsight (only use when analyzing it, as it adds overhead). Without any prefix, it runs the OpenMP CPU version.
                <cores> selects the number of CPU cores that we are reserving. For GPU runs, we use 1.
                <threads> in CPU, it selects the number of software threads that we are going to spawn. In GPU, it is the dimension of the 2D block of threads, e.g., 16 means a block of 16x16 threads.
                <kernel_opt> selects the kernel implementation we are going to run. Depends on the application, e.g., matmul.

Note that inside run.sh there is an option “run_location” to push the job to the Adroit cluster or run locally. You only want to run locally for debugging correctness but must run on the Adroit cluster to collect performance results.


# A primer to Nvidia GPUs and threading in CUDA

In NVIDIA GPUs, the Streaming Multiprocessors (SMs) are the key computational units that execute CUDA kernels. The way threads and blocks are mapped to these SMs is crucial for understanding how CUDA programs achieve parallelism.

## Thread Hierarchy

Threads are the smallest unit of execution in CUDA. They execute the kernel code and can communicate and synchronize within their block.
Blocks are groups of threads that execute the same kernel code independently of other blocks. Threads within a block can share data through shared memory and can synchronize their execution.
Grids consist of multiple blocks that are dispatched to execute a kernel.

## Mapping to SMs

Block Assignment: CUDA blocks are assigned to SMs. Each SM can handle multiple blocks simultaneously, depending on the resources (registers, shared memory) required by a block and the resources available on the SM.
Thread Execution: Within each block, threads are organized into warps. A warp is the basic unit of thread scheduling in NVIDIA GPUs. For most architectures, a warp consists of 32 threads.
These threads are executed in SIMT (Single Instruction, Multiple Thread) fashion, meaning they execute the same instruction at any given cycle but operate on different data.

## Execution Flow

Block Dispatch: When a kernel is launched, the CUDA driver and runtime determine the distribution of blocks across the available SMs based on the grid and block dimensions defined by the programmer. A single block is executed within an SM, never across SMs.
Warp Scheduling: Within each SM, warps are scheduled for execution. An SM has a finite number of warp schedulers and execution units, allowing multiple warps to be in various stages of execution concurrently.
Resource Allocation: The number of blocks and warps that can be executed in parallel on an SM is limited by the SM's resources. These resources include registers, shared memory, and the maximum number of threads and warps the SM can manage. If a block requires more resources than what is available on an SM, it will have to wait until sufficient resources are free before it can be scheduled.

## Dynamic Mapping

Occupancy: The ratio of active warps to the maximum number of warps supported on an SM at one time is known as occupancy. Higher occupancy does not always lead to better performance, but it can indicate better utilization of the GPU resources.
Load Balancing: The CUDA runtime and hardware aim to balance the load across all SMs to maximize throughput. Blocks may be distributed in a round-robin fashion or according to other scheduling algorithms that aim to optimize the utilization of SMs.

## How to reason about Block size and SMs?

The mapping of threads and blocks to SMs is a dynamic process aimed at maximizing the utilization of GPU resources.
The way CUDA kernels are written, including the choice of grid and block sizes, can significantly impact how effectively the GPU's computational capabilities are utilized.
Understanding the architecture of the specific NVIDIA GPU (such as the number of SMs, the amount of shared memory per SM, etc.) is crucial for optimizing CUDA applications for performance.

## Choosing Block size

In CUDA programming, the choice of block size is crucial for the performance and efficiency of a GPU application. The trade-off between larger and smaller block sizes involves several factors:

Occupancy: A larger block size may reduce the occupancy of a kernel, as fewer blocks can be active on a multiprocessor simultaneously due to limited resources (registers and shared memory). Conversely, a smaller block size can increase occupancy, allowing more blocks to be active at the same time, which can improve latency hiding and increase throughput.
Resource Utilization: Larger blocks might utilize shared memory and registers more efficiently, allowing for better data reuse and coalesced memory accesses. However, they might also lead to resource contention and underutilization if the problem size doesn’t perfectly match the block size, leading to idle threads within a block.
Parallelism: Smaller blocks can increase the granularity of parallelism, potentially allowing a more flexible distribution of work across the GPU. This can be particularly beneficial for applications with irregular workload distributions across threads. However, too small blocks might lead to inefficiencies in execution, as the overhead of managing a larger number of blocks might outweigh the benefits of increased parallelism.
