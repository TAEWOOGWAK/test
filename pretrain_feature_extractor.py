"""
Pretrain a feature extractor on the raw dataset.

Used by main_DM_clustered.py to extract per-class features for K-means
clustering before cluster-wise distillation. The model trained here is
NOT the same as the random-init network DM uses during distillation —
this one is properly trained on labels so its penultimate features
carry semantic structure (cluster modes will be meaningful).

Usage
-----
  python pretrain_feature_extractor.py --dataset CIFAR10 --model ResNet18BN

Output
------
  result/feature_extractor_<dataset>_<model>.pt   (state_dict)
  result/log_pretrain_<dataset>_<model>_<timestamp>.log
"""

import os
import sys
import time
import random
import warnings
import argparse
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime

warnings.filterwarnings('ignore')

from utils import get_dataset, get_network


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='CIFAR10')
    parser.add_argument('--model', type=str, default='ResNet18BN')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--data_path', type=str, default='data')
    parser.add_argument('--save_path', type=str, default='result')
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42,
                        help='Master seed for reproducibility.')
    args = parser.parse_args()

    _set_global_seed(args.seed)
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not os.path.exists(args.data_path):
        os.mkdir(args.data_path)
    if not os.path.exists(args.save_path):
        os.mkdir(args.save_path)

    # ── Tee logger ──────────────────────────────────────────────────────────
    log_name = 'log_pretrain_%s_%s_%s.log' % (
        args.dataset, args.model,
        datetime.now().strftime('%Y%m%d_%H%M%S'))
    log_path = os.path.join(args.save_path, log_name)
    log_file = open(log_path, 'w', encoding='utf-8', buffering=1)
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
    print('[log] writing to %s' % log_path)
    print('[log] start time: %s' % datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print('Hyper-parameters:\n', args.__dict__)
    t_start = time.time()

    # ── Dataset ─────────────────────────────────────────────────────────────
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test, testloader = \
        get_dataset(args.dataset, args.data_path)

    trainloader = torch.utils.data.DataLoader(
        dst_train, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers)

    # ── Model + optim ───────────────────────────────────────────────────────
    net = get_network(args.model, channel, num_classes, im_size)
    optimizer = torch.optim.SGD(net.parameters(),
                                lr=args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss().to(args.device)

    # ── Train ───────────────────────────────────────────────────────────────
    best_acc = 0.0
    for ep in range(args.epochs):
        net.train()
        loss_sum, n_correct, n_total = 0.0, 0, 0
        for x, y in trainloader:
            x, y = x.to(args.device), y.to(args.device)
            optimizer.zero_grad()
            out = net(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * x.size(0)
            n_correct += out.argmax(1).eq(y).sum().item()
            n_total += x.size(0)
        train_loss = loss_sum / n_total
        train_acc = n_correct / n_total
        scheduler.step()

        # eval
        net.eval()
        with torch.no_grad():
            test_correct, test_total = 0, 0
            for x, y in testloader:
                x, y = x.to(args.device), y.to(args.device)
                out = net(x)
                test_correct += out.argmax(1).eq(y).sum().item()
                test_total += x.size(0)
        test_acc = test_correct / test_total
        best_acc = max(best_acc, test_acc)

        print('[%s] ep %3d/%d  lr=%.4f  train_loss=%.4f  train_acc=%.4f  test_acc=%.4f  best=%.4f'
              % (datetime.now().strftime('%H:%M:%S'), ep + 1, args.epochs,
                 scheduler.get_last_lr()[0], train_loss, train_acc, test_acc, best_acc))

    # ── Save ────────────────────────────────────────────────────────────────
    save_name = 'feature_extractor_%s_%s.pt' % (args.dataset, args.model)
    save_path = os.path.join(args.save_path, save_name)
    state_dict = net.module.state_dict() if torch.cuda.device_count() > 1 else net.state_dict()
    torch.save(state_dict, save_path)
    print('Saved feature extractor weights to: %s' % save_path)
    print('Final test acc: %.4f   best test acc: %.4f' % (test_acc, best_acc))

    print('\n[log] end time: %s' % datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print('[log] elapsed: %.1f minutes (%.2f hours)'
          % ((time.time() - t_start) / 60.0, (time.time() - t_start) / 3600.0))
    print('[log] saved to: %s' % log_path)
    log_file.close()


if __name__ == '__main__':
    main()
