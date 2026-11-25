#!/bin/bash
# One-time setup on the cluster login node. Run from the repo root:   bash experiments/setup.sh
# Creates the conda env and downloads data into the repo (put the repo in $SCRATCH: data + checkpoints are large).
set -e
cd "$(dirname "$0")/.."
echo "Repo root: $(pwd)"
case "$(pwd)" in
  "$HOME"*) echo "WARNING: repo is under \$HOME. Home quotas are small; move it to \$SCRATCH if you can." ;;
esac

# 1. Environment (Python 3.10, torch 2.0.1 + CUDA 11.8, as pinned by the course)
#    On TAMU HPRC you may first need:  module load Anaconda3
module load Anaconda3/2024.02-1 2>/dev/null || true   # TAMU HPRC
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -q '^csce689_proj '; then
  conda create -y -n csce689_proj python=3.10
fi
conda activate csce689_proj
pip install -r requirements.txt
pip install gdown

# 2. Data (Google Drive IDs from the course README). ImageNet skipped: not needed for COCO retrieval.
mkdir -p datasets downloads
[ -f downloads/cc3m_subset_100k.tar.gz ] || gdown 142zQjlOw0Xw4tKzXMrQjYE6NtGRTeasT -O downloads/cc3m_subset_100k.tar.gz
[ -f downloads/mscoco_val.tar.gz ]       || gdown 142tMsnclHTTPpnTXHSeNgTUlBk4She6o -O downloads/mscoco_val.tar.gz
[ -f downloads/clip_train.tar.gz ]       || gdown 142xxRoMaHxX3BIfCw_1b_G_dgu-02Yq3 -O downloads/clip_train.tar.gz

[ -d datasets/cc3m_subset_100k ] || tar -xzf downloads/cc3m_subset_100k.tar.gz -C datasets
[ -d datasets/mscoco_val ]       || tar -xzf downloads/mscoco_val.tar.gz -C datasets
[ -d clip_train ]                || tar -xzf downloads/clip_train.tar.gz

# 3. Pre-download pretrained weights on the login node (compute nodes may have no internet)
export HUGGINGFACE_HUB_CACHE="$(pwd)/checkpoints/huggingface"
python -c "import timm; timm.create_model('resnet50', pretrained=True)"
python -c "from transformers import AutoModel, AutoTokenizer; AutoModel.from_pretrained('distilbert-base-uncased'); AutoTokenizer.from_pretrained('distilbert-base-uncased')"

# 4. Layout check (what clip.py expects)
echo "--- layout check ---"
ls clip_train/cc3m_train_subset.json clip_train/coco_val.json
ls -d datasets/cc3m_subset_100k datasets/mscoco_val/mscoco_val2014_subset_5k

# 5. CPU unit tests for the novelty loss
python tests/test_sogclr_fn.py

echo "Setup done. Next:  bash experiments/submit_all.sh"
