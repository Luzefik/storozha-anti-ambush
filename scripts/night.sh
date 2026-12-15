#!/usr/bin/env bash
# Train and compare everything unattended.
#
#   bash scripts/night.sh start      # runs in the background, survives closing the terminal
#   bash scripts/night.sh status
#   bash scripts/night.sh stop       # also fine: power cut, crash, closed laptop
#   bash scripts/night.sh --smoke    # rehearsal on the CPU with tiny settings
#
# `start` again continues where it stopped: finished folds are kept, an interrupted one goes
# on from its last full epoch. Needs no internet.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=(.venv/bin/python)
# one experiment per line, most useful first; may be extended while this runs
QUEUE=config/queue.txt
queue() { grep -v "^#" "$QUEUE" | grep .; }
OVERRIDE=()
MIN_FREE_MB=20000  # the other project's vLLM needs the whole GPU, so wait until it is gone
QUIET_MIN=10       # ... and not merely restarting
GRACE_S=60         # on battery for longer than this: stop, continue when the power is back
LATER=75           # exit code "not now": GPU taken or no power, does not count as a failure
LOG=runs/night.log
mkdir -p runs

case "${1:-}" in
  start)
    flock -n runs/night.lock true || { echo "already running, see: bash scripts/night.sh status"; exit 1; }
    inhibit=()
    if systemd-inhibit --what=idle:sleep true 2> /dev/null; then
      inhibit=(systemd-inhibit --what=idle:sleep --why="model training")
    fi
    setsid nohup "${inhibit[@]}" bash "$0" run >> "$LOG" 2>&1 < /dev/null &
    echo "started, log: $LOG"
    exit ;;
  status)
    if flock -n runs/night.lock true; then echo "not running"; else echo "running"; fi
    grep -a "^===" "$LOG" 2> /dev/null | tail -n 5
    tail -c 300 "$LOG" 2> /dev/null | tr '\r' '\n' | tail -n 2
    queue | grep -v "^final" | while read -r e _; do
      echo "$e: $(find runs/local -path "runs/local/$e-fold*/scores.json" 2> /dev/null | wc -l) folds done"
    done
    exit ;;
  stop)
    [[ -f runs/night.pid ]] && kill "$(cat runs/night.pid)" 2> /dev/null && echo "stopping"
    exit ;;
  run | --smoke) ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac

on_battery() { [[ "$(cat /sys/class/power_supply/A*/online 2> /dev/null | head -n 1)" == 0 ]]; }

if [[ "$1" == --smoke ]]; then
  export CUDA_VISIBLE_DEVICES=""
  tmp=${SMOKE_DIR:-$(mktemp -d)}
  mkdir -p "$tmp/results/metrics"
  PY=(nice -n 19 "${PY[@]}")
  OVERRIDE=(--override cv.k=2 cv.stride_pos=400 cv.stride_neg=900 infer.stride=400
    infer.track_stride=200 infer.imgsz=320 train.device=cpu train.imgsz=320 train.epochs=1
    torch_train.epochs=1 torch_train.batch=2 train.workers=2 "train.project=$tmp/runs"
    "paths.results_dir=$tmp/results" "paths.sampled_dir=$tmp/sampled" "paths.fold_dir=$tmp/folds")
  wait_ready() { :; }
  on_battery() { false; }
else
  exec 9> runs/night.lock
  flock -n 9 || { echo "already running"; exit 1; }
  echo $$ > runs/night.pid
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  wait_ready() { # GPU free and mains power on, for QUIET_MIN minutes in a row
    local quiet=0 free
    echo "=== $(date '+%F %T') waiting for a free GPU and mains power"
    while ((quiet < QUIET_MIN)); do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits --id=0) || free=0
      if ((free >= MIN_FREE_MB)) && ! on_battery; then quiet=$((quiet + 1)); else quiet=0; fi
      ((quiet < QUIET_MIN)) && sleep 60
    done
  }
fi
export HF_HUB_OFFLINE=1 YOLO_OFFLINE=1

child=
trap '[[ -n $child ]] && kill "$child" 2> /dev/null; wait; exit 143' INT TERM

run() { # run a command, stop it when the laptop goes to battery
  local unplugged=0
  "${PY[@]}" "$@" &
  child=$!
  while kill -0 "$child" 2> /dev/null; do
    sleep 5 &
    wait $!
    if on_battery; then unplugged=$((unplugged + 5)); else unplugged=0; fi
    if ((unplugged > GRACE_S)); then
      echo "=== $(date '+%F %T') on battery, pausing"
      kill "$child"
      wait "$child"
      child=
      return $LATER
    fi
  done
  wait "$child"
  local code=$?
  child=
  return $code
}

experiment() {
  if [[ $1 == final ]]; then # train on every video but test
    run scripts/train.py "$2" "${OVERRIDE[@]}"
    return
  fi
  run scripts/cross_validate.py "$1" "${OVERRIDE[@]}" || return
  run scripts/cross_validate.py "$1" --track "${OVERRIDE[@]}" || return
  # SAHI takes about 9x longer to score, so only for the baseline
  if [[ ${2:-} == sahi ]]; then
    run scripts/cross_validate.py "$1" --sahi "${OVERRIDE[@]}" || return
  fi
}

failed=()
declare -A seen
next() { # first line of the queue that this run has not tried
  local e o
  while read -r e o; do
    [[ -z ${seen[$e $o]:-} ]] && { exp=$e option=$o; return 0; }
  done < <(queue)
  return 1
}
while next; do
  seen[$exp $option]=1
  tries=3
  [[ "$1" == --smoke ]] && tries=1
  while ((tries > 0)); do
    wait_ready
    echo "=== $(date '+%F %T') $exp"
    experiment "$exp" $option
    code=$?
    ((code == 0)) && break
    ((code != LATER)) && tries=$((tries - 1))
    echo "=== $(date '+%F %T') $exp interrupted (code $code), tries left: $tries"
  done
  ((code == 0)) || failed+=("$exp")
  run scripts/compare.py --videos cv --baseline y26s-freeze-before "${OVERRIDE[@]}" > /dev/null ||
    failed+=("compare after $exp")
done
echo "=== $(date '+%F %T') finished, failed: ${failed[*]:-none}"
((${#failed[@]} == 0))
