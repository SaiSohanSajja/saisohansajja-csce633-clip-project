#!/bin/bash
# Submit all experiments. Run from the repo root:   bash experiments/submit_all.sh
# Every run shares the same settings (see train.slurm); only the flags below differ.
# Comment out lines you do not need. Priority order: top = most important.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs output

sub() { name=$1; shift; echo "submitting $name: $@"; sbatch --job-name="$name" experiments/train.slurm "$name" "$@"; }

# --- baselines (same code, same seed: fair comparison) ---
sub clip_base        --ita_type clip
sub sogclr_base      --ita_type sogclr

# --- novelty 1: false-negative-aware SogCLR (thresholds from the CPU proxy: 0.9 flagged almost nothing) ---
sub sogclr_fn_t50    --ita_type sogclr_fn --fn_threshold 0.5 --fn_alpha 0.0 --fn_start_epoch 5 --fn_topk 2
sub sogclr_fn_t70    --ita_type sogclr_fn --fn_threshold 0.7 --fn_alpha 0.0 --fn_start_epoch 5 --fn_topk 2
sub sogclr_fn_t50_a5 --ita_type sogclr_fn --fn_threshold 0.5 --fn_alpha 0.5 --fn_start_epoch 5 --fn_topk 2

# --- novelty 2: cosine temperature schedule ---
sub sogclr_tcos      --ita_type sogclr --temp_sched cosine --temp_min 0.01 --temp_max 0.05 --temp_period 10

# --- both together ---
sub sogclr_fn_tcos   --ita_type sogclr_fn --fn_threshold 0.5 --fn_alpha 0.0 --fn_start_epoch 5 --fn_topk 2 \
                     --temp_sched cosine --temp_min 0.01 --temp_max 0.05 --temp_period 10

squeue -u "$USER"
