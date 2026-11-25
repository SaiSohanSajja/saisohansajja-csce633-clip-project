"""
Partial fine-tuning, step 2: train ResNet-18's last block (layer4, ImageNet init) together with the projection heads.
Unlike train_heads.py, the image encoder itself changes during training, so the embedding space keeps moving, which is
closer to end-to-end CLIP training. Text stays frozen (mean-pooled DistilBERT features).

Usage (from repo root):
  python proxy/train_finetune.py --feat_dir ../data/features --loss sogclr --temp_sched cosine --gamma 0.2 --tau_consistent --out x.json
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from train_heads import coco_eval, scheduled_temperature  # noqa: E402  (also patches .cuda and sys.path)
from models.losses import CLIP_Loss, SogCLR_FN_Loss  # noqa: E402


class ImageTower(nn.Module):
    def __init__(self, layer4, d_out=256):
        super().__init__()
        self.layer4 = layer4
        self.head = nn.Linear(512, d_out)

    def forward(self, x):
        return self.head(self.layer4(x).mean((2, 3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat_dir', required=True)
    ap.add_argument('--loss', choices=['clip', 'sogclr'], required=True)
    ap.add_argument('--n_train', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3, help='heads')
    ap.add_argument('--lr_enc', type=float, default=1e-4, help='layer4')
    ap.add_argument('--wd', type=float, default=0.02)
    ap.add_argument('--temp', type=float, default=0.01)
    ap.add_argument('--gamma', type=float, default=0.8)
    ap.add_argument('--temp_sched', default='none', choices=['none', 'cosine'])
    ap.add_argument('--temp_min', type=float, default=0.01)
    ap.add_argument('--temp_max', type=float, default=0.05)
    ap.add_argument('--temp_period', type=float, default=10.0)
    ap.add_argument('--tau_consistent', action='store_true')
    ap.add_argument('--txt_tag', default='_100k')
    ap.add_argument('--train_part', default='block', choices=['layer4', 'block'],
                    help='block: train only the last residual block of layer4 (first block frozen, precomputed in memory)')
    ap.add_argument('--eval_every', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    fd = args.feat_dir
    l3 = np.load(os.path.join(fd, 'cc3m_l3.npy'), mmap_mode='r')
    txt = torch.from_numpy(np.load(os.path.join(fd, f'cc3m_txt{args.txt_tag}.npy')).astype(np.float32))
    n = min(len(l3), len(txt)) if not args.n_train else args.n_train
    txt = txt[:n]
    tx_mu, tx_sd = txt.mean(0), txt.std(0) + 1e-6
    txt = (txt - tx_mu) / tx_sd
    c_l3 = np.load(os.path.join(fd, 'coco_l3.npy'), mmap_mode='r')
    c_txt = (torch.from_numpy(np.load(os.path.join(fd, f'coco_txt{args.txt_tag}.npy')).astype(np.float32)) - tx_mu) / tx_sd
    txt2img = torch.from_numpy(np.load(os.path.join(fd, 'coco_txt2img.npy'))).long()
    img2txt = {int(k): torch.tensor(v) for k, v in json.load(open(os.path.join(fd, 'coco_img2txt.json'))).items()}

    import timm
    base = timm.create_model('resnet18', pretrained=True, num_classes=0)
    if args.train_part == 'block':
        # precompute the frozen first block of layer4 once; only layer4[1] is trained
        frozen = copy.deepcopy(base.layer4[0]).eval()
        def pre(arr, m):
            out = []
            with torch.no_grad():
                for i in range(0, m, 1000):
                    out.append(frozen(torch.from_numpy(np.asarray(arr[i:min(i + 1000, m)], dtype=np.float32))).half())
            return torch.cat(out)
        t_pre = time.time()
        l3 = pre(l3, n)
        c_l3 = pre(c_l3, len(c_l3))
        print(f'  precomputed layer4[0] for {n} + {len(c_l3)} images in {time.time() - t_pre:.0f}s', flush=True)
        img_tower = ImageTower(copy.deepcopy(base.layer4[1]))
    else:
        img_tower = ImageTower(copy.deepcopy(base.layer4))
    del base
    txt_head = nn.Linear(txt.shape[1], 256)
    opt = torch.optim.AdamW([
        {'params': img_tower.layer4.parameters(), 'lr': args.lr_enc},
        {'params': list(img_tower.head.parameters()) + list(txt_head.parameters()), 'lr': args.lr}], weight_decay=args.wd)
    steps_per_epoch = n // args.bs
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))

    if args.loss == 'clip':
        crit = CLIP_Loss(world_size=1, temperature=args.temp)
    else:   # SogCLR_FN_Loss with threshold > 1 is exactly SogCLR (unit-tested)
        crit = SogCLR_FN_Loss(N=n, gamma=args.gamma, temperature=args.temp, world_size=1, bsz=args.bs,
                              fn_threshold=2.0, device='cpu', tau_consistent=args.tau_consistent)

    def set_train():
        img_tower.train(); txt_head.train()
        for mod in img_tower.layer4.modules():     # keep ImageNet BatchNorm statistics fixed (standard for fine-tuning)
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()

    @torch.no_grad()
    def evaluate():
        img_tower.eval(); txt_head.eval()
        get = (lambda i: c_l3[i:i + 500].float()) if torch.is_tensor(c_l3) else               (lambda i: torch.from_numpy(np.asarray(c_l3[i:i + 500], dtype=np.float32)))
        emb = torch.cat([img_tower(get(i)) for i in range(0, len(c_l3), 500)])
        ident = nn.Identity()
        return coco_eval(ident, txt_head, emb, c_txt, txt2img, img2txt)

    curve, t0 = [], time.time()
    for epoch in range(args.epochs):
        set_train()
        perm = torch.randperm(n)
        losses = []
        for s in range(steps_per_epoch):
            ids = perm[s * args.bs:(s + 1) * args.bs]
            if torch.is_tensor(l3):
                x = l3[ids].float()
            else:
                ids_sorted, order = torch.sort(ids)
                x = torch.from_numpy(np.asarray(l3[ids_sorted.numpy()], dtype=np.float32))
                inv = torch.empty_like(order); inv[order] = torch.arange(len(order))
                x = x[inv]                               # back to the permutation order of ids
            if args.temp_sched != 'none':
                crit.temperature = scheduled_temperature(args, epoch + s / steps_per_epoch)
            zi = F.normalize(img_tower(x), dim=-1)
            zt = F.normalize(txt_head(txt[ids]), dim=-1)
            loss = crit(zi, zt) if args.loss == 'clip' else crit(zi, zt, ids, ids, epoch)[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if epoch == 0 and s == 20:
                print(f'  ~{(time.time() - t0) / 21 * steps_per_epoch / 60:.1f} min/epoch', flush=True)
        rec = {'epoch': epoch + 1, 'loss': float(np.mean(losses)), 'tau': float(getattr(crit, 'temperature', args.temp))}
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            rec.update(evaluate())
        curve.append(rec)
        msg = f"ep {epoch + 1:2d} loss {rec['loss']:.4f}"
        if 'r_mean' in rec:
            msg += f" | i2t R@1 {rec['i2t_r1']:.2f} t2i R@1 {rec['t2i_r1']:.2f} r_mean {rec['r_mean']:.2f}"
        print(msg + f'  ({time.time() - t0:.0f}s)', flush=True)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump({'config': vars(args), 'n_train': n, 'final': curve[-1], 'curve': curve,
               'seconds': time.time() - t0}, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
