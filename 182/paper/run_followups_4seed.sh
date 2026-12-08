#!/usr/bin/env bash
# Run from the 182-project repository root, on one 8xH100 node, after node_setup.sh.
# This is a prospective experiment plan, not an executed job. Review it before running.
set -euo pipefail
LOG_DIR=${LOG_DIR:-182/results/raw/review-followup-reproduction}
mkdir -p "$LOG_DIR"
git rev-parse HEAD > "$LOG_DIR/commit.txt"
nvidia-smi > "$LOG_DIR/nvidia-smi.txt"
# Clear variants and extra logging from the caller's environment.
unset ANVIL_KERNEL ANVIL_ABLATE ANVIL_BANKS VAL_CURVE TRAIN_LOSS_EVERY SAVE_CHECKPOINT
run_arm() {
    local seed=$1 arm=$2
    local -a flags=()
    case "$arm" in
        A) ;; # unchanged record
        B) flags=(ANVIL_KERNEL=gram222s ANVIL_BANKS=mlp_bank);;
        C) flags=(ANVIL_KERNEL=gram222 ANVIL_BANKS=mlp_bank);;
        D) flags=(ANVIL_ABLATE=skip_matrix ANVIL_BANKS=mlp_bank);;
        *) echo "Unknown arm: $arm" >&2; exit 2;;
    esac
    env RUN_METRICS=1 TRAIN_SEED="$seed" "${flags[@]}" \
        torchrun --standalone --nproc_per_node=8 train_gpt.py \
        2>&1 | tee "$LOG_DIR/seed${seed}_${arm}.log"
}
# Warm-up runs, excluded from all reported estimates. All arms warm before measurement.
for arm in A B C D; do run_arm 99 "$arm"; done
# Reconstructed observed four-seed Williams-design block, seeds 14–17.
# Order balances each arm's position and predecessor across each block.
seeds=(14 15 16 17)
orders=('B C A D' 'D A C B' 'A B D C' 'C D B A')
printf 'seed,order\n' > "$LOG_DIR/order.csv"
for i in "${!seeds[@]}"; do
    seed=${seeds[$i]}
    printf '%s,%s\n' "$seed" "${orders[$i]}" >> "$LOG_DIR/order.csv"
    for arm in ${orders[$i]}; do run_arm "$seed" "$arm"; done
done
