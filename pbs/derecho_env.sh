# Derecho environment: CUDA-aware Cray MPICH behind MPItrampoline. Source it in every job script.

module --force purge
module load ncarenv/25.10 nvhpc/25.9 cuda/12.9.0 cray-mpich/8.1.32

export JULIA_DEPOT_PATH=/glade/work/$USER/julia_depot
export JULIAUP_DEPOT_PATH=/glade/u/home/$USER/.julia
export MPITRAMPOLINE_LIB=/glade/work/$USER/mpiwrapper-v2.11.0-cray-mpich-8.1.32/lib64/libmpiwrapper.so
export MPICH_GPU_SUPPORT_ENABLED=1
export JULIA_MPI_HAS_CUDA=true
export JULIA_CUDA_MEMORY_POOL=none
export JULIA_NUM_THREADS=4
export JULIA_CMD="julia +1.13.2 --startup-file=no"
