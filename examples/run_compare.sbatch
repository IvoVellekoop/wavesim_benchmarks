#!/bin/bash
# parameters for slurm
# SBATCH -J mie_vector_time      # job name, don't use spaces, keep it short
#SBATCH -J scalar_freespace_2d  # job name, don't use spaces, keep it short
#SBATCH -c 1                    # number of cores, 2
#SBATCH -p main,bmpi            # partition to use (main,bmpi)
#SBATCH --gres=gpu:1            # number of gpus 1, remove if you don't use gpu's
#SBATCH --constraint=a40        # gpu type (e.g., l40s, a40, [a40|l40s])
#SBATCH --mem=3gb              # Job memory request
#SBATCH --time=32-00:00         # time limit 32 days

# Create a directory for this job on the node
ScratchDir="/local/${SLURM_JOBID}"
if [ -d "$ScratchDir" ]; then
   echo "'$ScratchDir' already found !"
else
   echo "'$ScratchDir' not found, creating !"
   mkdir $ScratchDir
fi
cd $ScratchDir

# # Copy input and executable to the node
# instead of copying everything, just copy the necessary files
cp -r ${SLURM_SUBMIT_DIR}/MatScat .
cp -r ${SLURM_SUBMIT_DIR}/wavesim_benchmarks .
cp -r ${SLURM_SUBMIT_DIR}/examples .
mkdir -p logs
cp -r ${SLURM_SUBMIT_DIR}/logs .

# It's nice to have some information logged for debugging
echo "Date              = $(date)"
echo "Hostname          = $(hostname -s)" # log hostname
echo "Working Directory = $(pwd)"
echo "Number of nodes used        : "$SLURM_NNODES
echo "Number of MPI ranks         : "$SLURM_NTASKS
echo "Number of threads           : "$SLURM_CPUS_PER_TASK
echo "Number of MPI ranks per node: "$SLURM_TASKS_PER_NODE
echo "Number of threads per core  : "$SLURM_THREADS_PER_CORE
echo "Name of nodes used          : "$SLURM_JOB_NODELIST
echo "Gpu devices                 : "$CUDA_VISIBLE_DEVICES
# Print GPU name
echo "GPU Name                    : $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Starting worker: "

# Run the job -- make sure that it terminates itself before time is up
# python examples/scalar_freespace_1d.py
python examples/scalar_freespace_2d.py
# python examples/vector_mie.py

# Copy output back to the master, comment with # if not used
cp -r logs/ ${SLURM_SUBMIT_DIR}/

# Clean up on the compute node !
cd ~
if [ -d "$ScratchDir" ]; then
   echo "'$ScratchDir' found and removing files."
   rm -rf $ScratchDir
else
   echo "Warning: '$ScratchDir' NOT found."
fi

# Done.
