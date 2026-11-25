#!/bin/bash
# Generic training job. Usage (from repo root):
#   sbatch --job-name=<run_name> experiments/train.slurm <run_name> [extra clip.py args...]
# Example:
#   sbatch --job-name=clip_base experiments/train.slurm clip_base --ita_type clip
#SBATCH --time=15:00:00
#SBATCH --mem=40G
#SBATCH --output=./logs/%x.%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=1
#SBATCH --partition=gpu

set -e
RUN=$1; shift

module load Anaconda3/2024.02-1 2>/dev/null || true   # TAMU HPRC
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate csce689_proj
export PYTHONPATH="$PYTHONPATH:./bimodal_exps"
export HUGGINGFACE_HUB_CACHE="$(pwd)/checkpoints/huggingface"

echo "Run: $RUN   extra args: $@"
nvidia-smi

# Shared settings = course defaults, identical for every run so comparisons are fair:
#   AdamW, lr 2e-4, wd 0.02, batch 128, 30 epochs, cosine LR, 5 warmup epochs, tau 0.01, gamma 0.8, seed 42
python ./bimodal_exps/clip.py \
    --data_path ./datasets \
    --ann_path ./clip_train \
    --train_file cc3m_train_subset.json \
    --train_image_root cc3m_subset_100k/ \
    --output_dir output/${RUN} \
    --init_model \
    --use_amp \
    --opt adamW \
    --temp 0.01 \
    --sogclr_gamma 0.8 \
    --sched cosine \
    --no-distributed \
    --seed 42 \
    --epochs 30 \
    --save_every 10 \
    "$@"

# Evaluate the final checkpoint on MS-COCO right away
python ./bimodal_exps/clip.py \
    --data_path ./datasets \
    --ann_path ./clip_train \
    --train_file cc3m_train_subset.json \
    --train_image_root cc3m_subset_100k/ \
    --output_dir output/${RUN}/eval_30 \
    --init_model \
    --use_amp \
    --no-distributed \
    "$@" \
    --evaluate --checkpoint output/${RUN}/checkpoint_30.pth

python experiments/summarize.py
