#!/usr/bin/env bash
# Rerun every experiment of the return package (E1-E6, posthoc, compare, figures) on this machine.
# Usage: bash scripts/rerun_all.sh <ptbxl_raw_dir>
# Resumable: a finished step leaves logs/state/<step>.done and is skipped; E1 also skips finished seeds.
set -uo pipefail
cd "$(dirname "$0")/.."
RAW="${1:?give the PTB-XL 1.0.3 folder}"
PY=.venv/bin/python
LOG=logs/rerun_all-$(date +%y%m%d).log
STATE=logs/state
mkdir -p "$STATE"
RUNS=../../results/ptbxl_conformal/runs
ACCESS=../../results/ptbxl_conformal/TEST_ACCESS_LOG.md
CONFIGS=(stage3_c0_crop stage3_c0 stage3_c0_small stage3_feat_lr)  # main model first

step() {  # step <name> <command...>
  local name=$1; shift
  [ -f "$STATE/$name.done" ] && { echo "$(date +%T) skip  $name" >> "$LOG"; return 0; }
  echo "$(date +%T) start $name" >> "$LOG"
  local t0=$SECONDS
  if "$@" >> "$LOG" 2>&1; then
    touch "$STATE/$name.done"
    echo "$(date +%T) done  $name ($((SECONDS - t0)) s)" >> "$LOG"
  else
    echo "$(date +%T) FAIL  $name, see above" >> "$LOG"
    exit 1
  fi
}

for c in "${CONFIGS[@]}"; do
  run=$(grep -m1 '^run_name:' "configs/$c.yaml" | awk '{print $2}')
  step "$c-all" $PY -m ecgdig.cli all --config "configs/$c.yaml" --profile local \
    --set "profiles.local.raw_dir=$RAW"
  step "$c-posthoc" $PY -m ecgdig.posthoc --run-dir "$RUNS/${run}__local" --test-access-log "$ACCESS"
done
step compare $PY -m ecgdig.cli compare --profile local --set "profiles.local.raw_dir=$RAW" \
  --config $(printf 'configs/%s.yaml ' "${CONFIGS[@]}")
step figures $PY -m ecgdig.viz --results results --profile local --out results/figures
echo "$(date +%T) ALL DONE" >> "$LOG"
