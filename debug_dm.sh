#!/bin/bash
# ============================================================================
# DEBUG runner — minimal settings to verify the 4 scripts run end-to-end.
#
# All durations are slashed to sanity-check scale:
#   pretrain      : 2 epochs           (just to write feature_extractor_*.pt)
#   DM Iteration  : 20                 (20 update steps of synthetic pixels)
#   eval_interval : 10                 (eval at iter 0, 10, 20 — avoids nan final)
#   exp / eval    : 1 × 1              (single distillation, single eval ConvNet)
#   batch_real    : 4                  (tiny DM matching batch)
#   epoch_eval_train : 50              (short eval training)
#   t-SNE points  : ALL real (50000)   (slowest step ~10-30 min)
#
# Skipped vs full pipeline:
#   - baseline IPC=1 and IPC=50 (IPC=10 covers the same code paths)
#   - cluster-wise IPC=50 (K=10 already exercises clustering branch)
#   - cluster-wise IPC=1 (K=1 = no clustering, trivial)
#
# Numbers in the log are MEANINGLESS — this is only a "does it crash?" run.
# To speed up the t-SNE step, add `--n_real_per_class 1000` to the [4/4] call.
# ============================================================================

set -u
cd "$(dirname "$0")"

DATASET="CIFAR10"
RUN_DIR="result/debug_$(date +%Y%m%d_%H%M%S)_${DATASET}"
mkdir -p "${RUN_DIR}"
echo "[$(date +%T)] DEBUG run — dataset=${DATASET}  RUN_DIR=${RUN_DIR}"

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
echo "[$(date +%T)] GPU=${CUDA_VISIBLE_DEVICES}"

# ── [1/4] pretrain feature extractor (2 epochs) ─────────────────────────────
echo "[$(date +%T)] === [1/4] pretrain (epochs=2) ==="
python pretrain_feature_extractor.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --epochs 2 \
    --seed 42 \
    --save_path "${RUN_DIR}"

# ── [2/4] baseline DM, IPC=10 (Iteration=20, 1 exp, 1 eval, batch_real=4) ───
# --eval_interval 10 so eval_it_pool = [0, 10, 20] — final iter included
# → accs_all_exps gets populated → no nan in Final Results
echo "[$(date +%T)] === [2/4] baseline DM (ipc=10, Iteration=20) ==="
python main_DM.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 10 \
    --dsa_strategy color_crop_cutout_flip_scale_rotate \
    --init real \
    --lr_img 1 \
    --num_exp 1 \
    --num_eval 1 \
    --Iteration 20 \
    --eval_interval 10 \
    --epoch_eval_train 50 \
    --batch_real 4 \
    --seed 42 \
    --save_path "${RUN_DIR}"

# ── [3/4] cluster-wise DM, IPC=10 (Iteration=20, 1 exp, 1 eval, batch_real=4) ─
echo "[$(date +%T)] === [3/4] cluster-wise DM (ipc=10, Iteration=20) ==="
python main_DM_clustered.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 10 \
    --dsa_strategy color_crop_cutout_flip_scale_rotate \
    --init real \
    --lr_img 1 \
    --num_exp 1 \
    --num_eval 1 \
    --Iteration 20 \
    --eval_interval 10 \
    --epoch_eval_train 50 \
    --batch_real 4 \
    --seed 42 \
    --save_path "${RUN_DIR}"

# ── [4/4] t-SNE viz, IPC=10 (uses ALL real images by default) ───────────────
# Warning: t-SNE on 50000 points takes 10-30 min. To speed up, add
# --n_real_per_class 1000 (or smaller) to subsample.
echo "[$(date +%T)] === [4/4] t-SNE viz (ipc=10) ==="
python tsne_visualize.py \
    --dataset "${DATASET}" \
    --model ResNet18BN \
    --ipc 10 \
    --seed 42 \
    --save_path "${RUN_DIR}"

echo
echo "[$(date +%T)] DEBUG done. Outputs in: ${RUN_DIR}"
echo "  Check that all four sections ran without error and the following files exist:"
echo "    ${RUN_DIR}/feature_extractor_${DATASET}_ResNet18BN.pt"
echo "    ${RUN_DIR}/res_DM_${DATASET}_ResNet18BN_10ipc.pt"
echo "    ${RUN_DIR}/res_DM_clustered_${DATASET}_ResNet18BN_10ipc.pt"
echo "    ${RUN_DIR}/tsne_${DATASET}_ResNet18BN_10ipc.png"
