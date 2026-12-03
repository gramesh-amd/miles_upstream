#!/bin/bash
#SBATCH -J v9tim-sft-fetch
#SBATCH -A ven136
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -o /lustre/orion/ven136/scratch/tgiantso/instella/shared/diag/v9tim/sft/logs/%x-%j.out
# Download step of the OCR-2 distillation SFT set (data_sft/README in the repo). Lux-specific paths.
#   sbatch fetch.sbatch [--only ocr2,taco,...]
set -uo pipefail; ulimit -c 0
R=/lustre/orion/ven136/scratch/tgiantso/instella; S=${SFT_SCRIPTS:-$R/shared/diag/v9tim/sft}; W=$R/data/sft/v9tim
SIF=$R/images/miles-rocm720-mi35x-20260727.sif
mkdir -p $W/dl
PX=http://proxy.ccs.ornl.gov:3128
E="--env HF_HOME=$R/hf --env HTTPS_PROXY=$PX --env HTTP_PROXY=$PX --env https_proxy=$PX --env http_proxy=$PX"
apptainer exec --cleanenv --bind /lustre/orion --bind $HOME $E $SIF /opt/venv/bin/python -u $S/fetch.py $W/dl "$@" || exit 1
# Contest dates for the date rule (Codeforces API, AtCoder Problems).
curl -sfL -x $PX --retry 5 -o $W/dl/cf_contests.json "https://codeforces.com/api/contest.list?gym=false" || echo "WARN: cf contest list failed"
curl -sfL -x $PX --retry 5 -o $W/dl/atcoder_contests.json "https://kenkoooo.com/atcoder/resources/contests.json" || echo "WARN: atcoder contest list failed"
ls -la $W/dl; du -sh $W/dl/*
apptainer exec --cleanenv --bind /lustre/orion --bind $HOME $SIF /opt/venv/bin/python -u $S/peek.py $W/dl
echo done
