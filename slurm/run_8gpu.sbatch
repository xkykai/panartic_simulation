#!/bin/bash
#SBATCH -p <gpu partition>
#SBATCH -A <account>
#SBATCH -N 1
#SBATCH --ntasks-per-node=8        # one MPI rank per GPU
#SBATCH --gres=gpu:8
#SBATCH -c 8
#SBATCH --exclusive
#SBATCH -t 24:00:00                # set to your partition's limit; longer runs are resubmitted (see README)
#SBATCH -o logs/%x-%j.out
# The run on the 8 GPUs of one node, for a config with gpus = 8. Submit from the repo root (mkdir -p logs first):
#   sbatch slurm/run_8gpu.sbatch my.toml
# MPI_ENV is a script that loads a CUDA-aware MPI and points MPItrampoline at it (MPITRAMPOLINE_LIB,
# MPITRAMPOLINE_MPIEXEC); the default is the NVHPC/HPC-X setup this was run with.
set -e
cd $SLURM_SUBMIT_DIR
source ${MPI_ENV:-$HOME/env_nvhpc_26.5.sh}
export JULIA_CUDA_MEMORY_POOL=none   # CUDA.jl's pool cannot be shared between processes, so MPI would stage through the host
nvidia-smi -L
julia +1.13 --threads=4 --project=. panarctic.jl ${1:-config.toml}   # starts one process per GPU
