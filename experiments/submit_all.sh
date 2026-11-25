#!/bin/bash
# Submit all experiments. Run from the repo root:   bash experiments/submit_all.sh
# Every run shares the same settings (see train.slurm); only the flags below differ.
# Later flags override train.slurm defaults (e.g. --sogclr_gamma 0.2 replaces 0.8).
# Priority order: top = most important. Comment out what your allocation cannot afford.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs output

sub() { name=$1; shift; echo "submitting $name: $@"; sbatch --job-name="$name" experiments/train.slurm "$name" "$@"; }
TCOS="--temp_sched cosine --temp_min 0.01 --temp_max 0.05 --temp_period 10"

# --- tier 1: the main claim (4 jobs) ---
sub clip_base          --ita_type clip
sub sogclr_base        --ita_type sogclr
sub sogclr_tcos_g02    --ita_type sogclr --sogclr_gamma 0.2 $TCOS
sub sogclr_tcos_tc_g02 --ita_type sogclr --sogclr_gamma 0.2 $TCOS --tau_consistent

# --- tier 2: gamma dose-response at course default gamma 0.8 (2 jobs) ---
sub sogclr_tcos        --ita_type sogclr $TCOS
sub sogclr_tcos_tc     --ita_type sogclr $TCOS --tau_consistent

# --- tier 3: second seed for the key pair (single-seed gaps of ~0.3 can be noise) ---
# sub sogclr_tcos_g02_s1    --ita_type sogclr --sogclr_gamma 0.2 $TCOS --seed 1
# sub sogclr_tcos_tc_g02_s1 --ita_type sogclr --sogclr_gamma 0.2 $TCOS --tau_consistent --seed 1

# --- optional: false-negative filter (neutral in the CPU proxy) ---
# sub sogclr_fn_t50    --ita_type sogclr_fn --fn_threshold 0.5 --fn_alpha 0.0 --fn_start_epoch 5 --fn_topk 2

squeue -u "$USER"
