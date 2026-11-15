"""
Partial fine-tuning, step 1: cache ResNet-18 activations after layer3 (input to the last block, layer4).
Then proxy/train_finetune.py trains layer4 itself plus the heads, so the image encoder really changes during training.

Writes <data_root>/features/<split>_l3.npy as a float16 memmap of shape [N, 256, res/16, res/16].
Usage (from repo root):
  python proxy/extract_layer3.py --data_root ../data --split cc3m
  python proxy/extract_layer3.py --data_root ../data --split coco
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from extract_features import ImageList


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--split', choices=['cc3m', 'coco'], required=True)
    ap.add_argument('--res', type=int, default=160)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    if args.split == 'coco':
        ann = json.load(open(os.path.join(args.data_root, 'clip_train', 'coco_val.json')))
        root = os.path.join(args.data_root, 'datasets', 'mscoco_val', 'mscoco_val2014_subset_5k')
    else:
        ann = json.load(open(os.path.join(args.data_root, 'clip_train', 'cc3m_train_subset.json')))
        root = os.path.join(args.data_root, 'datasets', 'cc3m_subset_100k')
    paths = [os.path.join(root, a['image']) for a in ann]

    import timm
    m = timm.create_model('resnet18', pretrained=True, num_classes=0).eval()
    trunk = torch.nn.Sequential(m.conv1, m.bn1, m.act1, m.maxpool, m.layer1, m.layer2, m.layer3)
    side = args.res // 16
    out_path = os.path.join(args.data_root, 'features', f'{args.split}_l3.npy')
    out = np.lib.format.open_memmap(out_path, mode='w+', dtype=np.float16, shape=(len(paths), 256, side, side))
    dl = DataLoader(ImageList(paths, args.res), batch_size=args.bs, num_workers=args.workers)
    i, t0 = 0, time.time()
    for k, (x, _) in enumerate(dl):
        f = trunk(x).half().numpy()
        out[i:i + len(f)] = f
        i += len(f)
        if k % 50 == 0:
            print(f'  {i}/{len(paths)}  {i / (time.time() - t0):.1f} img/s', flush=True)
    out.flush()
    print(f'done: {out_path} {out.shape} in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
