#!/bin/bash
# ============================================================================
# Run DM (Distribution Matching) end-to-end on one dataset.
#
# Per-run isolation:
#   Each bash invocation creates a fresh timestamped subdir under result/
#   so previous runs are NEVER overwritten. The path is exported as RUN_DIR
#   and passed as --save_path to every python script.
#
# Pipeline:
#   1) pretrain a feature extractor on raw images
#   2) baseline DM at IPC = 1, 10, 50 (official main_DM.py)
#   3) cluster-wise DM at IPC = 10, 50 (main_DM_clustered.py with
#      per-class K-means partition, K=IPC, one synthetic per cluster)
#   4) t-SNE visualization (4-panel figure per IPC)
#
# Log auto-saved to RUN_DIR/log_*.log via the Tee logger in each python script.
# ============================================================================

set -u
cd "$(dirname "$0")"

# ── User-editable settings ──────────────────────────────────────────────────
# Change this single line to switch dataset (CIFAR10 / CIFAR100 / SVHN / ...).
# All commands below use this variable.
DATASET="CIFAR10"

# ── Per-run output directory (no overwrite across runs) ─────────────────────
RUN_DIR="result/$(date +%Y%m%d_%H%M%S)_${DATASET}"
mkdir -p "${RUN_DIR}"
echo "[$(date +%T)] dataset=${DATASET}  RUN_DIR=${RUN_DIR}"

# ── Multi-GPU setup ─────────────────────────────────────────────────────────
# main_DM.py / main_DM_clustered.py use utils.get_network(), which wraps the
# model in nn.DataParallel automatically when torch.cuda.device_count() > 1
# (see utils.py:200-204). To use multiple GPUs, just expose them here.
#
#   CUDA_VISIBLE_DEVICES=0        single GPU (default)
#   CUDA_VISIBLE_DEVICES=0,1      two GPUs, DataParallel auto-enabled
#   CUDA_VISIBLE_DEVICES=0,1,2,3  four GPUs
#
# Override from the shell: `CUDA_VISIBLE_DEVICES=0,1 ./run_dm.sh`
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
echo "[$(date +%T)] GPU=${CUDA_VISIBLE_DEVICES}  (set CUDA_VISIBLE_DEVICES=0,1 for multi-GPU)"

# ── Step 1. Pretrain feature extractor (one time per RUN_DIR) ───────────────
# Trains ResNet18BN on raw ${DATASET} labels. Output:
#   ${RUN_DIR}/feature_extractor_${DATASET}_ResNet18BN.pt
# Loaded later by main_DM_clustered.py for K-means
# AND by tsne_visualize.py for feature extraction.
#
#   --epochs 100   default; gives ~94-95% test acc on CIFAR-10
#                  raise to 200 for slightly better features; lower to 50 for
#                  faster sanity but cluster quality may drop
echo "[$(date +%T)] === Pretrain feature extractor (ResNet18BN on ${DATASET}) ==="
python pretrain_feature_extractor.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --epochs 100 \
    --seed 42 \
    --save_path "${RUN_DIR}"

# ── Step 2. Baseline DM runs (official code, no modification) ───────────────
# Options copied verbatim from readme.md "Basic experiments" of the DM section,
# only --model swapped to ResNet18BN.
#
#   --dsa_strategy ...    : Differentiable Siamese Augmentation (DM paper default)
#   --init real           : init synthetic from random real samples (vs noise)
#   --lr_img 1            : learning rate for synthetic pixels
#                           (use 1 for CIFAR100 IPC ∈ {1,10,50,100,125};
#                            use 10 for IPC ∈ {200,500,1000,1250})
#   --num_exp 5           : 5 independent distillation runs (averaged at end)
#   --num_eval 5          : 5 random eval ResNets per run (5×5 = 25 acc numbers)
echo "[$(date +%T)] === Baseline DM, IPC=1 ==="
python main_DM.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 1 \
    --dsa_strategy color_crop_cutout_flip_scale_rotate \
    --init real \
    --lr_img 1 \
    --num_exp 5 \
    --num_eval 5 \
    --seed 42 \
    --save_path "${RUN_DIR}"

echo "[$(date +%T)] === Baseline DM, IPC=10 ==="
python main_DM.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 10 \
    --dsa_strategy color_crop_cutout_flip_scale_rotate \
    --init real \
    --lr_img 1 \
    --num_exp 5 \
    --num_eval 5 \
    --seed 42 \
    --save_path "${RUN_DIR}"

echo "[$(date +%T)] === Baseline DM, IPC=50 ==="
python main_DM.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 50 \
    --dsa_strategy color_crop_cutout_flip_scale_rotate \
    --init real \
    --lr_img 1 \
    --num_exp 5 \
    --num_eval 5 \
    --seed 42 \
    --save_path "${RUN_DIR}"

# ── Step 3. Cluster-wise DM runs (K-means K=IPC, 1 syn per cluster) ─────────
# Per class c, K-means partitions the real images into K=IPC clusters using
# features from the pretrained ResNet18BN. Each cluster is distilled INTO
# exactly 1 synthetic image. Total synthetic per class = IPC.
echo "[$(date +%T)] === Cluster-wise DM, IPC=10 (K=10 clusters per class) ==="
python main_DM_clustered.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 10 \
    --dsa_strategy color_crop_cutout_flip_scale_rotate \
    --init real \
    --lr_img 1 \
    --num_exp 5 \
    --num_eval 5 \
    --seed 42 \
    --save_path "${RUN_DIR}"

echo "[$(date +%T)] === Cluster-wise DM, IPC=50 (K=50 clusters per class) ==="
python main_DM_clustered.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 50 \
    --dsa_strategy color_crop_cutout_flip_scale_rotate \
    --init real \
    --lr_img 1 \
    --num_exp 5 \
    --num_eval 5 \
    --seed 42 \
    --save_path "${RUN_DIR}"

# ── Step 4. t-SNE visualization (per IPC) ───────────────────────────────────
# 2x2 panel using the pretrained encoder features:
#   (a) raw real, colored by class
#   (b) within-class clusters for one representative class
#   (c) raw + baseline DD overlay
#   (d) raw + cluster-wise DD overlay
# All panels share one t-SNE embedding for direct visual comparison.
# Output: ${RUN_DIR}/tsne_${DATASET}_ResNet18BN_<ipc>ipc.png
echo "[$(date +%T)] === t-SNE viz, IPC=10 ==="
python tsne_visualize.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 10 \
    --seed 42 \
    --save_path "${RUN_DIR}"

echo "[$(date +%T)] === t-SNE viz, IPC=50 ==="
python tsne_visualize.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 50 \
    --seed 42 \
    --save_path "${RUN_DIR}"

echo
echo "[$(date +%T)] done. All outputs in: ${RUN_DIR}"
