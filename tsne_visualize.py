"""
t-SNE visualization using the pretrained feature extractor.

For a given IPC, produces a 2x2 panel figure:
  (a) Raw real data, colored by class                          (class structure)
  (b) Within-class clusters for one representative class       (cluster structure)
  (c) Raw + baseline DD overlay, colored by class              (baseline spread)
  (d) Raw + cluster-wise DD overlay, colored by class          (our method spread)

All four panels share ONE t-SNE embedding so positions are directly comparable.

Inputs (must exist before running):
  result/feature_extractor_<dataset>_<model>.pt
  result/res_DM_<dataset>_<model>_<ipc>ipc.pt
  result/res_DM_clustered_<dataset>_<model>_<ipc>ipc.pt

Output:
  result/tsne_<dataset>_<model>_<ipc>ipc.png
  result/log_tsne_<dataset>_<model>_<ipc>ipc_<timestamp>.log
"""

import os
import sys
import time
import random
import warnings
import argparse
import numpy as np
import torch
from datetime import datetime

warnings.filterwarnings('ignore')


def _set_global_seed(seed):
    """Make all sources of randomness deterministic for reproducibility."""
    import utils as _utils
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    _utils._get_network_call_count = 0

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from scipy.spatial import ConvexHull, QhullError

from utils import get_dataset, get_network


class _Tee:
    """Mirror stdout to terminal and a log file simultaneously."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, msg):
        for s in self.streams:
            s.write(msg)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()


@torch.no_grad()
def _embed(net, x, device, batch=512):
    net.eval()
    feats = []
    for s in range(0, x.shape[0], batch):
        chunk = x[s:s + batch].to(device)
        f = net.embed(chunk) if hasattr(net, 'embed') else net.module.embed(chunk)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='CIFAR10')
    parser.add_argument('--model', type=str, default='ResNet18BN')
    parser.add_argument('--ipc', type=int, default=10)
    parser.add_argument('--data_path', type=str, default='data')
    parser.add_argument('--save_path', type=str, default='result')
    parser.add_argument('--feature_extractor_path', type=str, default=None)
    parser.add_argument('--baseline_pt', type=str, default=None,
                        help='Baseline DM .pt. Defaults to '
                             'result/res_DM_<dataset>_<model>_<ipc>ipc.pt')
    parser.add_argument('--clustered_pt', type=str, default=None,
                        help='Cluster-wise DM .pt. Defaults to '
                             'result/res_DM_clustered_<dataset>_<model>_<ipc>ipc.pt')
    parser.add_argument('--n_real_per_class', type=int, default=-1,
                        help='How many raw images per class to subsample for t-SNE. '
                             '-1 = use ALL real images per class (slow t-SNE for CIFAR-10: '
                             '~10-30 min on 50000 points).')
    parser.add_argument('--cluster_panel_class', type=int, default=0,
                        help='Which class to show in panel (b) cluster structure.')
    parser.add_argument('--exp_index', type=int, default=0,
                        help='Which exp from data_save list to use (0..num_exp-1).')
    parser.add_argument('--tsne_perplexity', type=float, default=30.0)
    parser.add_argument('--tsne_seed', type=int, default=42)
    parser.add_argument('--seed', type=int, default=42,
                        help='Master seed for reproducibility.')
    args = parser.parse_args()

    _set_global_seed(args.seed)
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not os.path.exists(args.save_path):
        os.mkdir(args.save_path)

    # ── default file paths ──────────────────────────────────────────────────
    if args.feature_extractor_path is None:
        args.feature_extractor_path = os.path.join(
            args.save_path, 'feature_extractor_%s_%s.pt' % (args.dataset, args.model))
    if args.baseline_pt is None:
        args.baseline_pt = os.path.join(
            args.save_path, 'res_DM_%s_%s_%dipc.pt' % (args.dataset, args.model, args.ipc))
    if args.clustered_pt is None:
        args.clustered_pt = os.path.join(
            args.save_path,
            'res_DM_clustered_%s_%s_%dipc.pt' % (args.dataset, args.model, args.ipc))

    # ── Tee logger ──────────────────────────────────────────────────────────
    log_name = 'log_tsne_%s_%s_%dipc_%s.log' % (
        args.dataset, args.model, args.ipc,
        datetime.now().strftime('%Y%m%d_%H%M%S'))
    log_path = os.path.join(args.save_path, log_name)
    log_file = open(log_path, 'w', encoding='utf-8', buffering=1)
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    print('[log] writing to %s' % log_path)
    print('[log] start time: %s' % datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print('Hyper-parameters:\n', args.__dict__)
    t_start = time.time()

    # ── existence checks ────────────────────────────────────────────────────
    for path, label in [(args.feature_extractor_path, 'feature extractor'),
                        (args.baseline_pt, 'baseline DM .pt'),
                        (args.clustered_pt, 'cluster-wise DM .pt')]:
        if not os.path.isfile(path):
            raise FileNotFoundError('%s not found at %s' % (label, path))

    # ── Dataset (real images, normalized) ──────────────────────────────────
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test, testloader = \
        get_dataset(args.dataset, args.data_path)

    images_all = torch.stack([dst_train[i][0] for i in range(len(dst_train))], dim=0)
    labels_all = torch.tensor([dst_train[i][1] for i in range(len(dst_train))], dtype=torch.long)
    indices_class = [[] for _ in range(num_classes)]
    for i, lab in enumerate(labels_all.tolist()):
        indices_class[lab].append(i)
    print('Loaded %s train: %d images, %d classes' % (args.dataset, images_all.shape[0], num_classes))

    # ── Load pretrained encoder ─────────────────────────────────────────────
    feat_net = get_network(args.model, channel, num_classes, im_size).to(args.device)
    state = torch.load(args.feature_extractor_path, map_location=args.device, weights_only=False)
    target = feat_net.module if torch.cuda.device_count() > 1 else feat_net
    target.load_state_dict(state)
    feat_net.eval()

    # Encoder accuracy sanity check
    with torch.no_grad():
        n_c, n_t = 0, 0
        for x_test, y_test in testloader:
            x_test, y_test = x_test.to(args.device), y_test.to(args.device)
            out = feat_net(x_test)
            n_c += out.argmax(1).eq(y_test).sum().item()
            n_t += x_test.size(0)
    print('Feature extractor test acc: %.4f (%d/%d)' % (n_c / n_t, n_c, n_t))

    # ── Subsample raw real for plot (-1 = use all) ─────────────────────────
    rng = np.random.RandomState(args.tsne_seed)
    real_idx = []
    real_lbl = []
    for c in range(num_classes):
        pool = indices_class[c]
        n = len(pool) if args.n_real_per_class < 0 else min(args.n_real_per_class, len(pool))
        if n == len(pool):
            chosen = np.array(pool)  # all
        else:
            chosen = rng.choice(pool, size=n, replace=False)
        real_idx.extend(chosen.tolist())
        real_lbl.extend([c] * n)
    real_imgs = images_all[real_idx]
    real_lbl = np.array(real_lbl)
    print('Raw real for t-SNE: %d images (%s per class)'
          % (real_imgs.shape[0], 'all' if args.n_real_per_class < 0 else str(args.n_real_per_class)))

    # ── K-means on the SUBSAMPLED real (for panel b consistency) ───────────
    # Note: main_DM_clustered.py runs K-means on ALL class images. For viz we
    # use the same logic but on subsampled images so panel (b) is faithful to
    # what panel (a) shows. The cluster MEMBERSHIPS will be a strict subset
    # of the true clustering used during distillation.
    real_feats_for_kmeans = _embed(feat_net, real_imgs, args.device)
    cluster_labels_per_class = np.full(real_imgs.shape[0], -1, dtype=int)
    for c in range(num_classes):
        mask = real_lbl == c
        feats_c = real_feats_for_kmeans[mask]
        km = KMeans(n_clusters=args.ipc, random_state=0, n_init=10)
        cl = km.fit_predict(feats_c)
        cluster_labels_per_class[mask] = cl
    print('K-means per class done (K=IPC=%d on subsampled real).' % args.ipc)

    # ── Load baseline + clustered distilled (exp_index) ─────────────────────
    # weights_only=False because .pt contains accs_all_exps (numpy scalars)
    # alongside the tensor data — PyTorch 2.6+ default rejects numpy globals.
    base_blob = torch.load(args.baseline_pt, map_location='cpu', weights_only=False)
    base_data = base_blob['data'][args.exp_index]
    base_imgs, base_lbl = base_data[0], base_data[1]
    print('Loaded baseline DD exp %d: %d images' % (args.exp_index, base_imgs.shape[0]))

    clu_blob = torch.load(args.clustered_pt, map_location='cpu', weights_only=False)
    clu_data = clu_blob['data'][args.exp_index]
    clu_imgs, clu_lbl = clu_data[0], clu_data[1]
    print('Loaded clustered DD exp %d: %d images' % (args.exp_index, clu_imgs.shape[0]))

    # ── One unified t-SNE on the union of all point sets ───────────────────
    real_feats = real_feats_for_kmeans  # reuse
    base_feats = _embed(feat_net, base_imgs, args.device)
    clu_feats = _embed(feat_net, clu_imgs, args.device)

    all_feats = np.concatenate([real_feats, base_feats, clu_feats], axis=0)
    n_real = real_feats.shape[0]
    n_base = base_feats.shape[0]
    n_clu = clu_feats.shape[0]
    print('Total points for t-SNE: %d  (real=%d, baseline=%d, clustered=%d)'
          % (all_feats.shape[0], n_real, n_base, n_clu))

    print('Running t-SNE (perplexity=%.0f)...' % args.tsne_perplexity)
    tsne = TSNE(n_components=2, perplexity=args.tsne_perplexity,
                random_state=args.tsne_seed, init='pca')
    emb = tsne.fit_transform(all_feats)
    emb_real = emb[:n_real]
    emb_base = emb[n_real:n_real + n_base]
    emb_clu = emb[n_real + n_base:]
    print('t-SNE done.')

    # ── Plot 2x2 ────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    cmap_class = plt.get_cmap('tab10', num_classes)

    # (a) raw colored by class
    ax = axes[0, 0]
    for c in range(num_classes):
        mask = real_lbl == c
        label = class_names[c] if c < len(class_names) else str(c)
        ax.scatter(emb_real[mask, 0], emb_real[mask, 1],
                   c=[cmap_class(c)], s=10, alpha=0.5, label=label)
    ax.set_title('(a) Raw real data — colored by class  (%d per class)'
                 % args.n_real_per_class, fontsize=12)
    ax.legend(loc='best', fontsize=8, ncol=2)
    ax.set_xticks([]); ax.set_yticks([])

    # (b) within-class clusters for cluster_panel_class — filled regions via convex hull
    ax = axes[0, 1]
    c0 = args.cluster_panel_class
    mask = real_lbl == c0
    cluster_ids = cluster_labels_per_class[mask]
    pts = emb_real[mask]
    cmap_cluster = plt.get_cmap('tab20', args.ipc) if args.ipc <= 20 else plt.get_cmap('hsv', args.ipc)

    # Draw filled convex hull per cluster (regions) + dots on top
    hull_patches = []
    hull_colors = []
    for k in range(args.ipc):
        m = cluster_ids == k
        cluster_pts = pts[m]
        if len(cluster_pts) >= 3:
            try:
                hull = ConvexHull(cluster_pts)
                poly = Polygon(cluster_pts[hull.vertices], closed=True)
                hull_patches.append(poly)
                hull_colors.append(cmap_cluster(k))
            except QhullError:
                pass  # collinear points etc.
    if hull_patches:
        pc = PatchCollection(hull_patches, alpha=0.25,
                             facecolors=hull_colors,
                             edgecolors='black', linewidths=0.6)
        ax.add_collection(pc)
    for k in range(args.ipc):
        m = cluster_ids == k
        ax.scatter(pts[m, 0], pts[m, 1], c=[cmap_cluster(k)], s=24,
                   edgecolors='black', linewidths=0.3,
                   label='cluster %d' % k)
    ax.set_title('(b) K-means clusters within class %d  (K=%d)' % (c0, args.ipc), fontsize=12)
    if args.ipc <= 10:
        ax.legend(loc='best', fontsize=8, ncol=2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.autoscale_view()

    # (c) raw (class-colored) + baseline DD overlay (stars)
    ax = axes[1, 0]
    for c in range(num_classes):
        mask = real_lbl == c
        ax.scatter(emb_real[mask, 0], emb_real[mask, 1],
                   c=[cmap_class(c)], s=10, alpha=0.35)
    for c in range(num_classes):
        m = base_lbl.numpy() == c
        ax.scatter(emb_base[m, 0], emb_base[m, 1], c=[cmap_class(c)], s=160,
                   marker='*', edgecolors='black', linewidths=0.8)
    ax.set_title('(c) Baseline DM (IPC=%d) — distilled stars on class-colored raw'
                 % args.ipc, fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])

    # (d) raw (class-colored) + cluster-wise DD overlay (stars)
    ax = axes[1, 1]
    for c in range(num_classes):
        mask = real_lbl == c
        ax.scatter(emb_real[mask, 0], emb_real[mask, 1],
                   c=[cmap_class(c)], s=10, alpha=0.35)
    for c in range(num_classes):
        m = clu_lbl.numpy() == c
        ax.scatter(emb_clu[m, 0], emb_clu[m, 1], c=[cmap_class(c)], s=160,
                   marker='*', edgecolors='black', linewidths=0.8)
    ax.set_title('(d) Cluster-wise DM (IPC=%d, K=%d) — distilled stars on class-colored raw'
                 % (args.ipc, args.ipc), fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle('t-SNE on %s (%s features, encoder test acc=%.3f)'
                 % (args.dataset, args.model, n_c / n_t), fontsize=14, y=1.00)
    plt.tight_layout()
    out_path = os.path.join(args.save_path,
                            'tsne_%s_%s_%dipc.png' % (args.dataset, args.model, args.ipc))
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print('Saved figure: %s' % out_path)

    print('\n[log] end time: %s' % datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print('[log] elapsed: %.1f minutes' % ((time.time() - t_start) / 60.0))
    print('[log] saved to: %s' % log_path)
    log_file.close()


if __name__ == '__main__':
    main()
