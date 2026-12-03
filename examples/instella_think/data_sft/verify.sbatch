#!/bin/bash
#SBATCH -J v9tim-sft-verify
#SBATCH -A ven136
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -o /lustre/orion/ven136/scratch/tgiantso/instella/shared/diag/v9tim/sft/logs/%x-%j.out
# verify.py with a private code_exec_server.py on this node (training-reward settings; own token in node-local tmp).
#   sbatch verify.sbatch <BUILD dir> <pool.jsonl,...> [verify.py args]
set -uo pipefail; ulimit -c 0
R=/lustre/orion/ven136/scratch/tgiantso/instella; S=$R/shared/diag/v9tim/sft
SIF=$R/images/miles-rocm720-mi35x-20260727.sif
I=$HOME/miles/examples/instella_think
BUILD="$1"; POOLS="$2"; shift 2
T=/mnt/bb/$SLURM_JOB_ID; mkdir -p $T; TOKF=$T/token; ( umask 077; python3 -c 'import secrets; print(secrets.token_hex(16))' > $TOKF )
PORT=18990
apptainer exec --cleanenv --bind /lustre/orion --bind $HOME --bind $T $SIF /opt/venv/bin/python -u $I/code_exec_server.py \
   --port $PORT --workers 200 --processes 8 --token-file $TOKF > $T/server.log 2>&1 &
SRV=$!
TOK=$(tr -d '[:space:]' < $TOKF)
for _ in $(seq 1 150); do curl -sf --noproxy '*' "http://127.0.0.1:$PORT/$TOK/health" >/dev/null && break; sleep 2; done
curl -sf --noproxy '*' "http://127.0.0.1:$PORT/$TOK/health" || { echo "sandbox never healthy"; tail -20 $T/server.log; exit 1; }
echo
apptainer exec --cleanenv --bind /lustre/orion --bind $HOME --env CODE_EXEC_API_URL=http://127.0.0.1:$PORT/$TOK \
   --env PYTHONPATH=$S:$I/data_v8:$I $SIF /opt/venv/bin/python -u $S/verify.py --build "$BUILD" --pools "$POOLS" "$@"
rc=$?
kill $SRV 2>/dev/null
echo "exit $rc"
