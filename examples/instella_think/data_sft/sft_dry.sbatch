#!/bin/bash
#SBATCH -J v9tim-sft-dry
#SBATCH -A ven136
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:20:00
#SBATCH -o /lustre/orion/ven136/scratch/tgiantso/instella/shared/diag/v9tim/sft/logs/%x-%j.out
# DRY_RUN of run_sft.sh in the container: prints the argv and parses it with miles' parser.
set -uo pipefail; ulimit -c 0
R=/lustre/orion/ven136/scratch/tgiantso/instella; S=$R/shared/diag/v9tim/sft
apptainer exec --cleanenv --bind /lustre/orion --bind $HOME $R/images/miles-rocm720-mi35x-20260727.sif bash -c "
source /opt/venv/bin/activate; cd \$HOME/miles
while IFS= read -r l || [ -n \"\$l\" ]; do [[ \"\$l\" =~ ^[[:space:]]*(#|\$) ]] || export \"\$l\"; done < $S/$1
DRY_RUN=1 bash \$SFT_RUN_SCRIPT"
