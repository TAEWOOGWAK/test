"""
Cluster-wise DM (Distribution Matching) for Dataset Distillation.

Difference vs main_DM.py:
  1. Before training, partition each class into K=IPC clusters using K-means
     on features from a PRETRAINED feature extractor
     (result/feature_extractor_<dataset>_<model>.pt — produced by
     pretrain_feature_extractor.py).
  2. Each synthetic image is matched to ONE specific cluster, not the whole
     class. So synthetic[c*ipc + k] is distilled from cluster k of class c.

Output: result/res_DM_clustered_<dataset>_<model>_<ipc>ipc.pt
"""

import os
import sys
import time
import copy
import random
import warnings
import argparse
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime
from torchvision.utils import save_image

warnings.filterwarnings('ignore')

from utils import (get_loops, get_dataset, get_network, get_eval_pool,
                   evaluate_synset, get_daparam, match_loss, get_time,
                   TensorDataset, epoch, DiffAugment, ParamDiffAug)


def _set_global_seed(seed):
    """Make all sources of randomness deterministic for reproducibility."""
    import utils as _utils
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    _utils._get_network_call_count = 0  # reset get_network deterministic counter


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


def _kmeans_per_class(images_all, indices_class, num_classes, K, feat_extractor,
                      device, batch=512):
    """Run K-means with K clusters per class on penultimate features.

    Returns indices_cluster: dict[c][k] = list of image indices.
    Uses sklearn for stable K-means (avoids reinventing).
    """
    from sklearn.cluster import KMeans

    indices_cluster = {c: {k: [] for k in range(K)} for c in range(num_classes)}
    feat_extractor.eval()

    with torch.no_grad():
        for c in range(num_classes):
            idx_c = indices_class[c]
            feats_c = []
            for s in range(0, len(idx_c), batch):
                x = images_all[idx_c[s:s + batch]].to(device)
                f = feat_extractor.embed(x) if hasattr(feat_extractor, 'embed') \
                    else feat_extractor.module.embed(x)
                feats_c.append(f.cpu().numpy())
            feats_c = np.concatenate(feats_c, axis=0)  # (N_c, D)

            n_init_arg = 10  # sklearn default; quiet override for new sklearn
            km = KMeans(n_clusters=K, random_state=0, n_init=n_init_arg)
            labels = km.fit_predict(feats_c)
            for local_i, global_i in enumerate(idx_c):
                indices_cluster[c][int(labels[local_i])].append(int(global_i))

            sizes = [len(indices_cluster[c][k]) for k in range(K)]
            print('  class %3d: cluster sizes = [min=%d, max=%d, mean=%.1f, all=%s]'
                  % (c, min(sizes), max(sizes), float(np.mean(sizes)),
                     str(sizes) if K <= 10 else 'omit'))

    return indices_cluster


def main():

    parser = argparse.ArgumentParser(description='Parameter Processing')
    parser.add_argument('--dataset', type=str, default='CIFAR10', help='dataset')
    parser.add_argument('--model', type=str, default='ConvNet', help='model')
    parser.add_argument('--ipc', type=int, default=50, help='image(s) per class; ALSO = K (clusters per class)')
    parser.add_argument('--eval_mode', type=str, default='SS', help='eval_mode')
    parser.add_argument('--num_exp', type=int, default=5, help='the number of experiments')
    parser.add_argument('--num_eval', type=int, default=20, help='the number of evaluating randomly initialized models')
    parser.add_argument('--epoch_eval_train', type=int, default=1000, help='epochs to train a model with synthetic data')
    parser.add_argument('--Iteration', type=int, default=20000, help='training iterations')
    parser.add_argument('--eval_interval', type=int, default=2000,
                        help='evaluate every N iterations (also at iter 0 and Iteration). '
                             'Default 2000. Lower for debug (e.g., 10) to get eval at end '
                             'with small Iteration.')
    parser.add_argument('--lr_img', type=float, default=1.0, help='learning rate for updating synthetic images')
    parser.add_argument('--lr_net', type=float, default=0.01, help='learning rate for updating network parameters')
    parser.add_argument('--batch_real', type=int, default=256, help='batch size for real data')
    parser.add_argument('--batch_train', type=int, default=256, help='batch size for training networks')
    parser.add_argument('--init', type=str, default='real', help='noise/real: initialize synthetic images from random noise or randomly sampled real images.')
    parser.add_argument('--dsa_strategy', type=str, default='color_crop_cutout_flip_scale_rotate', help='differentiable Siamese augmentation strategy')
    parser.add_argument('--data_path', type=str, default='data', help='dataset path')
    parser.add_argument('--save_path', type=str, default='result', help='path to save results')
    parser.add_argument('--dis_metric', type=str, default='ours', help='distance metric')
    parser.add_argument('--feature_extractor_path', type=str, default=None,
                        help='path to pretrained feature extractor; defaults to '
                             'result/feature_extractor_<dataset>_<model>.pt')
    parser.add_argument('--seed', type=int, default=42,
                        help='Master seed for reproducibility (torch, numpy, python, cudnn).')

    args = parser.parse_args()
    _set_global_seed(args.seed)
    args.method = 'DM_clustered'
    args.outer_loop, args.inner_loop = get_loops(args.ipc)
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    args.dsa_param = ParamDiffAug()
    args.dsa = False if args.dsa_strategy in ['none', 'None'] else True

    if not os.path.exists(args.data_path):
        os.mkdir(args.data_path)

    if not os.path.exists(args.save_path):
        os.mkdir(args.save_path)

    # ── Tee logger: mirror all prints to a timestamped log file in save_path ─
    _log_name = 'log_%s_%s_%s_%dipc_%s.log' % (
        args.method, args.dataset, args.model, args.ipc,
        datetime.now().strftime('%Y%m%d_%H%M%S'))
    _log_path = os.path.join(args.save_path, _log_name)
    _log_file = open(_log_path, 'w', encoding='utf-8', buffering=1)
    sys.stdout = _Tee(sys.__stdout__, _log_file)
    sys.stderr = _Tee(sys.__stderr__, _log_file)
    print('[log] writing to %s' % _log_path)
    print('[log] start time: %s' % datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    _t_start = time.time()

    eval_it_pool = np.arange(0, args.Iteration+1, args.eval_interval).tolist() if args.eval_mode == 'S' or args.eval_mode == 'SS' else [args.Iteration]
    if args.Iteration not in eval_it_pool:
        eval_it_pool.append(args.Iteration)  # ensure final iter is evaluated so accs_all_exps gets filled
    print('eval_it_pool: ', eval_it_pool)
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test, testloader = get_dataset(args.dataset, args.data_path)
    model_eval_pool = get_eval_pool(args.eval_mode, args.model, args.model)

    K = args.ipc  # K-means clusters per class (K = IPC, one synthetic per cluster)

    # ── Load pretrained feature extractor (for clustering) ──────────────────
    if args.feature_extractor_path is None:
        args.feature_extractor_path = os.path.join(
            args.save_path,
            'feature_extractor_%s_%s.pt' % (args.dataset, args.model))
    if not os.path.isfile(args.feature_extractor_path):
        raise FileNotFoundError(
            'Pretrained feature extractor not found at %s.\n'
            'Run first: python pretrain_feature_extractor.py --dataset %s --model %s'
            % (args.feature_extractor_path, args.dataset, args.model))
    print('Loading feature extractor from: %s' % args.feature_extractor_path)
    feat_net = get_network(args.model, channel, num_classes, im_size).to(args.device)
    state = torch.load(args.feature_extractor_path, map_location=args.device, weights_only=False)
    target = feat_net.module if torch.cuda.device_count() > 1 else feat_net
    target.load_state_dict(state)
    feat_net.eval()

    # ── Sanity check: report encoder test accuracy ─────────────────────────
    # Encoder quality directly affects K-means cluster quality. Log the
    # accuracy here so distillation runs always carry the encoder's score
    # in the same log file (no need to cross-reference the pretrain log).
    with torch.no_grad():
        n_correct, n_total = 0, 0
        for x_test, y_test in testloader:
            x_test = x_test.to(args.device)
            y_test = y_test.to(args.device)
            out = feat_net(x_test)
            n_correct += out.argmax(1).eq(y_test).sum().item()
            n_total += x_test.size(0)
        feat_net_test_acc = n_correct / n_total
    print('Feature extractor test accuracy on %s: %.4f (%d/%d)'
          % (args.dataset, feat_net_test_acc, n_correct, n_total))

    accs_all_exps = dict()
    for key in model_eval_pool:
        accs_all_exps[key] = []

    data_save = []

    for exp in range(args.num_exp):
        print('\n================== Exp %d ==================\n '%exp)
        print('Hyper-parameters: \n', args.__dict__)
        print('Evaluation model pool: ', model_eval_pool)

        ''' organize the real dataset '''
        images_all = []
        labels_all = []
        indices_class = [[] for c in range(num_classes)]

        images_all = [torch.unsqueeze(dst_train[i][0], dim=0) for i in range(len(dst_train))]
        labels_all = [dst_train[i][1] for i in range(len(dst_train))]
        for i, lab in enumerate(labels_all):
            indices_class[lab].append(i)
        images_all = torch.cat(images_all, dim=0).to(args.device)
        labels_all = torch.tensor(labels_all, dtype=torch.long, device=args.device)

        for c in range(num_classes):
            print('class c = %d: %d real images'%(c, len(indices_class[c])))

        # ── K-means clustering per class (K=IPC) ────────────────────────────
        print('\nRunning K-means per class (K=%d)...' % K)
        indices_cluster = _kmeans_per_class(
            images_all, indices_class, num_classes, K, feat_net, args.device)
        print('K-means done.\n')

        def get_images_in_cluster(c, k, n):
            """Sample n images from cluster k of class c.
            Uses replace=True if cluster smaller than n."""
            pool = indices_cluster[c][k]
            if len(pool) == 0:
                # fallback to class-level random if some cluster is empty
                pool = indices_class[c]
            if len(pool) >= n:
                idx = np.random.permutation(pool)[:n]
            else:
                idx = np.random.choice(pool, size=n, replace=True)
            return images_all[idx]

        for ch in range(channel):
            print('real images channel %d, mean = %.4f, std = %.4f'%(ch, torch.mean(images_all[:, ch]), torch.std(images_all[:, ch])))

        ''' initialize the synthetic data '''
        image_syn = torch.randn(size=(num_classes*args.ipc, channel, im_size[0], im_size[1]), dtype=torch.float, requires_grad=True, device=args.device)
        label_syn = torch.tensor([np.ones(args.ipc)*i for i in range(num_classes)], dtype=torch.long, requires_grad=False, device=args.device).view(-1)

        if args.init == 'real':
            # Init each synthetic[c*ipc+k] from one random real in cluster k
            print('initialize synthetic data from random real images within each cluster')
            for c in range(num_classes):
                for k in range(K):
                    image_syn.data[c*args.ipc + k] = get_images_in_cluster(c, k, 1)[0].detach().data
        else:
            print('initialize synthetic data from random noise')

        ''' training '''
        optimizer_img = torch.optim.SGD([image_syn, ], lr=args.lr_img, momentum=0.5)
        optimizer_img.zero_grad()
        print('%s training begins'%get_time())

        for it in range(args.Iteration+1):

            ''' Evaluate synthetic data '''
            if it in eval_it_pool:
                for model_eval in model_eval_pool:
                    print('-------------------------\nEvaluation\nmodel_train = %s, model_eval = %s, iteration = %d'%(args.model, model_eval, it))

                    print('DSA augmentation strategy: \n', args.dsa_strategy)
                    print('DSA augmentation parameters: \n', args.dsa_param.__dict__)

                    accs = []
                    for it_eval in range(args.num_eval):
                        net_eval = get_network(model_eval, channel, num_classes, im_size).to(args.device)
                        image_syn_eval, label_syn_eval = copy.deepcopy(image_syn.detach()), copy.deepcopy(label_syn.detach())
                        _, acc_train, acc_test = evaluate_synset(it_eval, net_eval, image_syn_eval, label_syn_eval, testloader, args)
                        accs.append(acc_test)
                    print('Evaluate %d random %s, mean = %.4f std = %.4f\n-------------------------'%(len(accs), model_eval, np.mean(accs), np.std(accs)))

                    if it == args.Iteration:
                        accs_all_exps[model_eval] += accs

                ''' visualize and save '''
                save_name = os.path.join(args.save_path, 'vis_%s_%s_%s_%dipc_exp%d_iter%d.png'%(args.method, args.dataset, args.model, args.ipc, exp, it))
                image_syn_vis = copy.deepcopy(image_syn.detach().cpu())
                for ch in range(channel):
                    image_syn_vis[:, ch] = image_syn_vis[:, ch]  * std[ch] + mean[ch]
                image_syn_vis[image_syn_vis<0] = 0.0
                image_syn_vis[image_syn_vis>1] = 1.0
                save_image(image_syn_vis, save_name, nrow=args.ipc)


            ''' Train synthetic data '''
            net = get_network(args.model, channel, num_classes, im_size).to(args.device)
            net.train()
            for param in list(net.parameters()):
                param.requires_grad = False

            embed = net.module.embed if torch.cuda.device_count() > 1 else net.embed

            loss_avg = 0

            ''' update synthetic data — per (class, cluster) pair

            Per-class batched layout (avoids size-1 tensors hitting the
            randf[:]=randf[0] memory-aliasing error in utils.rand_flip on
            newer PyTorch). Within a class we concat K real batches and
            K synthetic together, run DSA once with one seed (Siamese:
            same aug to all items), then reshape per-cluster for the loss.
            '''
            if 'BN' not in args.model:  # non-BN: per-class forward + loss accumulation
                loss = torch.tensor(0.0).to(args.device)
                for c in range(num_classes):
                    img_real_c = torch.cat(
                        [get_images_in_cluster(c, k, args.batch_real) for k in range(K)],
                        dim=0)  # (K * batch_real, C, H, W), ordered cluster_0..K-1
                    img_syn_c = image_syn[c*args.ipc:(c+1)*args.ipc].reshape(
                        (K, channel, im_size[0], im_size[1]))

                    if args.dsa:
                        seed = it * num_classes + c  # deterministic per (iter, class)
                        img_real_c = DiffAugment(img_real_c, args.dsa_strategy, seed=seed, param=args.dsa_param)
                        img_syn_c = DiffAugment(img_syn_c, args.dsa_strategy, seed=seed, param=args.dsa_param)

                    output_real_c = embed(img_real_c).detach()  # (K*batch_real, D)
                    output_syn_c = embed(img_syn_c)             # (K, D)

                    # per-cluster mean of real; syn is already 1-per-cluster
                    output_real_c = output_real_c.reshape(K, args.batch_real, -1).mean(dim=1)  # (K, D)
                    loss += torch.sum((output_real_c - output_syn_c)**2)

            else:  # BN: concat all classes for one big forward (BN stats need multi-class)
                images_real_all = []
                images_syn_all = []
                loss = torch.tensor(0.0).to(args.device)
                for c in range(num_classes):
                    img_real_c = torch.cat(
                        [get_images_in_cluster(c, k, args.batch_real) for k in range(K)],
                        dim=0)  # (K * batch_real, C, H, W), ordered cluster_0..K-1
                    img_syn_c = image_syn[c*args.ipc:(c+1)*args.ipc].reshape(
                        (K, channel, im_size[0], im_size[1]))

                    if args.dsa:
                        seed = it * num_classes + c  # deterministic per (iter, class)
                        img_real_c = DiffAugment(img_real_c, args.dsa_strategy, seed=seed, param=args.dsa_param)
                        img_syn_c = DiffAugment(img_syn_c, args.dsa_strategy, seed=seed, param=args.dsa_param)

                    images_real_all.append(img_real_c)
                    images_syn_all.append(img_syn_c)

                images_real_all = torch.cat(images_real_all, dim=0)  # (C * K * batch_real, ...)
                images_syn_all = torch.cat(images_syn_all, dim=0)    # (C * K, ...)

                output_real = embed(images_real_all).detach()
                output_syn = embed(images_syn_all)

                # num_classes * K sub-groups; each real has batch_real samples, each syn has 1
                loss += torch.sum(
                    (torch.mean(output_real.reshape(num_classes * K, args.batch_real, -1), dim=1)
                     - output_syn.reshape(num_classes * K, -1))**2)

            # Option A: normalize cluster-wise loss to baseline scale.
            # Cluster-wise has K times more matching sub-groups (num_classes*K
            # vs num_classes), so without this the gradient w.r.t. image_syn
            # would be K× larger than baseline at the same lr_img, causing
            # over-update / instability. Dividing by K makes lr_img directly
            # comparable to baseline's lr_img.
            loss = loss / K

            optimizer_img.zero_grad()
            loss.backward()
            optimizer_img.step()
            loss_avg += loss.item()

            loss_avg /= num_classes  # after the /K above, match baseline's per-class average

            if it % 10 == 0:
                print('%s iter = %05d, loss = %.4f' % (get_time(), it, loss_avg))

            if it == args.Iteration:
                data_save.append([copy.deepcopy(image_syn.detach().cpu()), copy.deepcopy(label_syn.detach().cpu())])
                torch.save(
                    {'data': data_save, 'accs_all_exps': accs_all_exps},
                    os.path.join(args.save_path,
                                 'res_DM_clustered_%s_%s_%dipc.pt' % (args.dataset, args.model, args.ipc)))


    print('\n==================== Final Results ====================\n')
    for key in model_eval_pool:
        accs = accs_all_exps[key]
        print('Run %d experiments, train on %s, evaluate %d random %s, mean  = %.2f%%  std = %.2f%%'%(args.num_exp, args.model, len(accs), key, np.mean(accs)*100, np.std(accs)*100))

    print('\n[log] end time: %s' % datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print('[log] elapsed: %.1f minutes (%.2f hours)' % ((time.time() - _t_start) / 60.0, (time.time() - _t_start) / 3600.0))
    print('[log] saved to: %s' % _log_path)
    _log_file.close()


if __name__ == '__main__':
    main()
