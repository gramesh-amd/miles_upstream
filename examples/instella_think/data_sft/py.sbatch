#!/bin/bash
#SBATCH -J v9tim-sft-py
#SBATCH -A ven136
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -o /lustre/orion/ven136/scratch/tgiantso/instella/shared/diag/v9tim/sft/logs/%x-%j.out
# Run one Python script of the SFT data build in the miles container on a compute node (Lux paths).
#   sbatch [-t ..] py.sbatch <script.py> [args...]
set -uo pipefail; ulimit -c 0
R=/lustre/orion/ven136/scratch/tgiantso/instella; S=${SFT_SCRIPTS:-$R/shared/diag/v9tim/sft}
SIF=$R/images/miles-rocm720-mi35x-20260727.sif
cd $S
apptainer exec --cleanenv --bind /lustre/orion --bind $HOME --env HF_HOME=$R/hf --env TOKENIZERS_PARALLELISM=true \
   --env PYTHONPATH=$S:$HOME/miles/examples/instella_think/data_v8:$HOME/miles/examples/instella_think:$HOME/miles \
   $SIF /opt/venv/bin/python -u "$@"
echo "exit $?"
