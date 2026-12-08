#!/usr/bin/env bash
# Four-arm MLP / cuBLAS follow-up on one 8xH100 node.
#
#   A  original ANVIL2
#   B  Gram-space + symmetric Triton kernel (gram222s), mlp_bank only
#   C  Gram-space + cuBLAS (gram222), mlp_bank only
#   D  MLP-only removal (skip_matrix), mlp_bank only
#
# Seeds 14-17 only: one balanced rotation (each arm once in each position).
# Seeds 18-21 were the same rotation again and were not run.
# One warm-up per arm (seed 99) is excluded from the means.
# Whole-run train_time_s on the final METRIC val line is the timing endpoint.
# Arm D is a measurement of exposed MLP-map cost, not a valid training run.
#
# Run this inside the Ubuntu 24.04 image (host glibc is 2.31; the FA3 kernel needs 2.34+).
# queue-hold/supervise.sh does that and waits until the FleetSpec sims have left the GPUs.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
# shellcheck disable=SC1091
source /home/dev_patel/182-project/.venv-run/bin/activate
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export DATA_PATH="${DATA_PATH:-/home/dev_patel/182-project}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat:/home/dev_patel/venv/lib/python3.12/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

STAMP="$(date +%Y%m%dT%H%M%S)"
OUT="${OUT:-$REPO/182/results/mlp-cublas-$STAMP}"
CACHE_ROOT="${CACHE_ROOT:-/mnt/work/dev_patel/pinned-caches/mlp-cublas}"
TIMEOUT_S="${TIMEOUT_S:-2400}"
NPROC="${NPROC:-8}"
mkdir -p "$OUT/stdout" "$CACHE_ROOT"
ln -sfn "$OUT" "$REPO/182/results/mlp-cublas-latest"

{
  echo "date $(date -Is)"
  echo "host $(hostname)"
  echo "sha $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo nogit)"
  echo "branch $(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null || echo nobranch)"
  echo "data $DATA_PATH"
  echo "python $(command -v python)"
  python -c 'import torch,triton; print("torch", torch.__version__); print("triton", triton.__version__)'
} | tee "$OUT/meta.txt"
git -C "$REPO" status --short > "$OUT/git-status.txt" || true
echo "out $OUT"

# Balanced schedule: each arm once in each position. Seed 99 warm-ups are not measured.
# Four seeds is one full rotation. That is the sample the reviews support: MLP-only
# ablation plus 8-GPU cuBLAS, with order balanced. A second rotation (seeds 18-21)
# would only tighten the interval on a ~50 ms effect.
WARMUP=(A B C D)
SEEDS=(14 15 16 17)
# shellcheck disable=SC2034
ORDER_14="B C A D"
ORDER_15="D A C B"
ORDER_16="A B D C"
ORDER_17="C D B A"
ORDER_18="C D B A"
ORDER_19="A B D C"
ORDER_20="D A C B"
ORDER_21="B C A D"

CSV="$OUT/runs.csv"
echo "kind,seed,arm,pos,attempt,returncode,status,train_time_s,val_loss,wall_s,anvil_line" > "$CSV"

apply_arm() {
  unset ANVIL_KERNEL ANVIL_ABLATE ANVIL_BANKS
  case "$1" in
    A) ;;
    B) export ANVIL_KERNEL=gram222s ANVIL_BANKS=mlp_bank ;;
    C) export ANVIL_KERNEL=gram222 ANVIL_BANKS=mlp_bank ;;
    D) export ANVIL_ABLATE=skip_matrix ANVIL_BANKS=mlp_bank ;;
    *) echo "unknown arm $1" >&2; return 2 ;;
  esac
}

gpus_quiet() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk 'BEGIN{ok=1} {if ($1+0 >= 1500) ok=0} END{exit !ok}'
}

wait_gpus() {
  local i
  for i in $(seq 1 60); do
    if gpus_quiet && ! ps -eo args | grep -E '[d]ip/dip.py|[s]ervepw.py|[d]ip/rtpw.py' >/dev/null; then
      return 0
    fi
    echo "gpus busy, waiting ($i)" 
    sleep 10
  done
  echo "GPUs still busy after 10 min" >&2
  return 1
}

run_one() {
  local kind="$1" seed="$2" arm="$3" pos="$4"
  local log="$OUT/stdout/${kind}_s${seed}_${arm}.out"
  local cache="$CACHE_ROOT/$arm"
  mkdir -p "$cache/inductor" "$cache/triton"
  if [[ -f "$log" ]] && grep -q 'METRIC val .* final=1' "$log"; then
    echo "skip $kind seed $seed arm $arm (already has a final val line)"
    record_from_log "$kind" "$seed" "$arm" "$pos" 1 0 "$log" 0
    return 0
  fi
  local attempt rc t0 wall status time_s loss anvil
  for attempt in 1 2; do
    if ! wait_gpus; then
      echo "skipping $kind seed=$seed arm=$arm: GPUs not free" | tee -a "$log"
      echo "$kind,$seed,$arm,$pos,$attempt,99,busy,,,," >> "$CSV"
      return 1
    fi
    apply_arm "$arm"
    export RUN_METRICS=1 TRAIN_SEED="$seed"
    export TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
    export TRITON_CACHE_DIR="$cache/triton"
    export TRAIN_LOG_DIR="$OUT/trainer/${kind}_s${seed}_${arm}"
    mkdir -p "$TRAIN_LOG_DIR"
    if [[ "$attempt" -eq 1 ]]; then : > "$log"; fi
    echo "=== $(date -Is) $kind seed=$seed arm=$arm pos=$pos attempt=$attempt ===" | tee -a "$log"
    echo "env ANVIL_KERNEL=${ANVIL_KERNEL-} ANVIL_ABLATE=${ANVIL_ABLATE-} ANVIL_BANKS=${ANVIL_BANKS-} TRAIN_SEED=$TRAIN_SEED" | tee -a "$log"
    t0=$(date +%s)
    rc=0
    timeout --signal=TERM "$TIMEOUT_S" \
      torchrun --standalone --nproc_per_node="$NPROC" train_gpt.py >> "$log" 2>&1 || rc=$?
    wall=$(( $(date +%s) - t0 ))
    # timeout kills the torchrun group; sweep any rank that still holds a GPU
    if ps -eo args | grep -q '[t]orchrun --standalone --nproc_per_node'; then
      ps -eo pid,args | awk '/torchrun --standalone --nproc_per_node/ && !/awk/ {print $1}' | xargs -r kill
      sleep 5
    fi
    anvil="$(grep -m1 '\[anvil-kernel\]' "$log" || true)"
    time_s=""
    loss=""
    status="failed"
    if [[ "$rc" -eq 0 ]] && grep -q 'METRIC val .* final=1' "$log"; then
      # last final line (there is one)
      local line
      line="$(grep 'METRIC val ' "$log" | grep 'final=1' | tail -1)"
      time_s="$(sed -n 's/.*train_time_s=\([0-9.]*\).*/\1/p' <<<"$line")"
      loss="$(sed -n 's/.*val_loss=\([0-9.]*\).*/\1/p' <<<"$line")"
      status="ok"
    elif [[ "$rc" -eq 124 ]]; then
      status="timeout"
    fi
    if [[ "$status" == ok ]]; then
      case "$arm" in
        A) [[ -z "$anvil" ]] || status="badbanner" ;;
        B) [[ "$anvil" == *'ANVIL_KERNEL=gram222s'* && "$anvil" == *'mlp_bank'* ]] || status="badbanner" ;;
        C) [[ "$anvil" == *'ANVIL_KERNEL=gram222 '* && "$anvil" != *gram222s* && "$anvil" == *'mlp_bank'* ]] || status="badbanner" ;;
        D) [[ "$anvil" == *'ANVIL_ABLATE=skip_matrix'* && "$anvil" == *'mlp_bank'* ]] || status="badbanner" ;;
      esac
    fi
    echo "$kind,$seed,$arm,$pos,$attempt,$rc,$status,$time_s,$loss,$wall,$(printf '%s' "$anvil" | tr ',' ';')" >> "$CSV"
    echo "result $kind seed=$seed arm=$arm attempt=$attempt rc=$rc status=$status train_time_s=${time_s:-na} val_loss=${loss:-na} wall_s=$wall" | tee -a "$log"
    if [[ "$status" == ok ]]; then
      return 0
    fi
    if [[ "$status" == badbanner ]]; then
      echo "arm $arm banner check failed: ${anvil:-missing}" | tee -a "$log"
    fi
    echo "attempt $attempt failed (rc=$rc status=$status); tail:" | tee -a "$OUT/failures.log"
    tail -n 30 "$log" | tee -a "$OUT/failures.log"
  done
  return 1
}

record_from_log() {
  local kind="$1" seed="$2" arm="$3" pos="$4" attempt="$5" rc="$6" log="$7" wall="$8"
  local line time_s loss anvil
  line="$(grep 'METRIC val ' "$log" | grep 'final=1' | tail -1)"
  time_s="$(sed -n 's/.*train_time_s=\([0-9.]*\).*/\1/p' <<<"$line")"
  loss="$(sed -n 's/.*val_loss=\([0-9.]*\).*/\1/p' <<<"$line")"
  anvil="$(grep -m1 '\[anvil-kernel\]' "$log" || true)"
  echo "$kind,$seed,$arm,$pos,$attempt,$rc,ok,$time_s,$loss,$wall,$(printf '%s' "$anvil" | tr ',' ';')" >> "$CSV"
}

summarize() {
  python - "$CSV" "$OUT/summary.txt" <<'PY'
import csv, statistics, sys
from collections import defaultdict
src, dst = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src)))
ok = [r for r in rows if r["status"] == "ok" and r["kind"] == "measured"]
by = defaultdict(dict)
for r in ok:
    by[int(r["seed"])][r["arm"]] = float(r["train_time_s"])
lines = []
def emit(s=""):
    lines.append(s)
    print(s)
emit(f"measured ok runs: {len(ok)} / seeds {sorted(by)}")
for arm in "ABCD":
    xs = [a[arm] for a in by.values() if arm in a]
    if xs:
        emit(f"arm {arm}: n={len(xs)} mean_train_s={statistics.mean(xs):.4f} sd={statistics.pstdev(xs) if len(xs)>1 else 0:.4f}")
    else:
        emit(f"arm {arm}: no successful measured runs")
losses = defaultdict(list)
for r in ok:
    if r["val_loss"]:
        losses[r["arm"]].append(float(r["val_loss"]))
for arm in "ABC":
    if losses[arm]:
        emit(f"arm {arm} val_loss mean={statistics.mean(losses[arm]):.6f} (arm D is not a valid training loss)")

def paired(x, y):
    ds = []
    for seed in sorted(by):
        a = by[seed]
        if x in a and y in a:
            ds.append(a[x] - a[y])
    return ds

def show(name, ds, scale=1000):
    if not ds:
        emit(f"{name}: no complete pairs")
        return
    mean = statistics.mean(ds)
    se = statistics.stdev(ds) / (len(ds) ** 0.5) if len(ds) > 1 else float("nan")
    emit(f"{name}: n={len(ds)} mean={mean*scale:.1f} ms  se={se*scale:.1f} ms  values_ms={[round(d*scale,1) for d in ds]}")

emit("")
emit("Paired differences of whole-run train time (positive means the first arm is slower):")
show("A-D  exposed MLP-map cost", paired("A", "D"))
show("A-C  Gram-space cuBLAS benefit", paired("A", "C"))
show("C-B  Triton kernel over cuBLAS", paired("C", "B"))
show("A-B  original optimization, replicated", paired("A", "B"))
ratios = []
for seed in sorted(by):
    a = by[seed]
    if all(k in a for k in "ABD"):
        den = a["A"] - a["D"]
        if den != 0:
            ratios.append((a["A"] - a["B"]) / den)
if ratios:
    emit(f"MLP headroom captured (T_A-T_B)/(T_A-T_D): n={len(ratios)} mean={statistics.mean(ratios):.3f} per-seed={[round(x,3) for x in ratios]}")
else:
    emit("MLP headroom captured: not enough A/B/D triples")
open(dst, "w").write("\n".join(lines) + "\n")
PY
}

fail_n=0
echo "---- warm-up (seed 99, one per arm, excluded from the endpoint) ----"
pos=0
for arm in "${WARMUP[@]}"; do
  pos=$((pos + 1))
  if ! run_one warmup 99 "$arm" "$pos"; then
    echo "warm-up arm $arm failed; stopping before measured runs" | tee -a "$OUT/failures.log"
    summarize || true
    exit 1
  fi
done

echo "---- measured seeds 14-17 ----"
for seed in "${SEEDS[@]}"; do
  varname="ORDER_$seed"
  # shellcheck disable=SC2086
  read -r -a arms <<< "${!varname}"
  pos=0
  for arm in "${arms[@]}"; do
    pos=$((pos + 1))
    if ! run_one measured "$seed" "$arm" "$pos"; then
      fail_n=$((fail_n + 1))
      echo "measured failure count $fail_n"
      if [[ "$fail_n" -ge 3 ]]; then
        echo "three measured failures; stopping" | tee -a "$OUT/failures.log"
        summarize || true
        exit 1
      fi
    fi
  done
done

summarize
echo "done $OUT"
exit 0
