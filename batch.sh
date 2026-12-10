#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:09:00
#SBATCH --output=sbatch/SLURM-grid-C1-T16-K2-O3.log
#SBATCH --mem-per-cpu=16G
#SBATCH --cpus-per-task=1
#SBATCH --job-name=grid-C1-T16-K2-O3
#SBATCH --distribution=block:block
#SBATCH --gres=gpu:nvidia_a100:1
#SBATCH --constraint=a100
srun ./bin/grid-C1-T16-K2-O3 > logs/grid-C1-T16-K2-O3.log
