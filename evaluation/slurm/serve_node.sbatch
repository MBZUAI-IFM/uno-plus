#!/usr/bin/env bash
#SBATCH --account=arch
#SBATCH --partition=main
#SBATCH --qos=arch
#SBATCH --time=1-00:00:00
# No #SBATCH --output here on purpose: a relative path resolves against the submit
# directory, and slurm fails the job outright when that directory has no runs/logs.
# launch.sh passes an absolute --output; a direct sbatch gets slurm-%j.out in cwd.
# One node of SGLang servers for a run. Each ready server writes its URL into $RUN_DIR/servers/; the client
# (client.sbatch) pulls from every registered server, so any number of these jobs can serve one run, and
# more can be added while it runs. They exit when the client creates $RUN_DIR/STOP.
# Env: SETTING=recycle|shared  MODE=uno|ar  TAG  [NGPU=8 PER_SERVER=16 BLOCK=8]
# Resources on the command line (full node: --exclusive --gres=gpu:8 --mem=0 --cpus-per-task=64).
: "${UNO_REPO:?export UNO_REPO (see evaluation/env.sh) before sbatch}"
set -uo pipefail
: "${SETTING:?}" "${MODE:?}" "${TAG:?}"
source $UNO_REPO/evaluation/slurm/lib_servers.sh
build_server_args
HOST=$(hostname)
echo "job=$SLURM_JOB_ID host=$HOST setting=$SETTING mode=$MODE tag=$TAG gpus=$NGPU tp=$TP servers=$NSERV sglang=$(git -C $SG log -1 --format=%h)"
start_servers 0.0.0.0
cleanup() { kill ${pids[@]} 2>/dev/null; rm -f $REG/$SLURM_JOB_ID-*.url; }
trap cleanup EXIT
registered=()
for i in $(seq 0 $((NSERV - 1))); do
  url=http://$HOST:${ports[$i]}
  if wait_healthy $url ${pids[$i]}; then
    echo $url > $REG/.tmp-$SLURM_JOB_ID-$i && mv $REG/.tmp-$SLURM_JOB_ID-$i $REG/$SLURM_JOB_ID-$i.url   # atomic
    registered+=($i); echo "registered $url $(date -u +%FT%TZ)"
  else
    echo "server $i did not become healthy"; tail -5 $LOGS/server$i.log
  fi
done
[[ ${#registered[@]} -gt 0 ]] || exit 1
while [[ ! -e $RUN_DIR/STOP ]]; do
  sleep 20
  for i in ${registered[@]}; do   # a dead server unregisters itself so nothing waits for it
    kill -0 ${pids[$i]} 2>/dev/null || { rm -f $REG/$SLURM_JOB_ID-$i.url; }
  done
done
echo "STOP found, shutting down $(date -u +%FT%TZ)"
