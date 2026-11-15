"""
Proxy experiment, step 2: train only the projection heads on frozen features, with the repo's real losses.

Encoders are frozen (features from extract_features.py); image and text heads are 2-layer MLPs to 256-d.
Everything else follows the course setup: batch 128, tau 0.01, gamma 0.8, AdamW, cosine LR, 30 epochs.
Evaluation: MS-COCO 5k retrieval (img->txt and txt->img R@1/5/10), same protocol as clip.py itm_eval.

Usage (from repo root):
  python proxy/train_heads.py --feat_dir ../data/features --loss sogclr_fn --fn_threshold 0.9 --seed 0 --out results/x.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bimodal_exps'))
torch.Tensor.cuda = lambda self, *a, **k: self          # original SogCLR_Loss hard-codes .cuda()
from models.losses import CLIP_Loss, SogCLR_Loss, SogCLR_FN_Loss, iSogCLR_TC_Loss  # noqa: E402


def scheduled_temperature(args, progress):
    # identical to clip.scheduled_temperature
    if args.temp_sched == 'cosine':
        phase = 2.0 * math.pi * progress / args.temp_period
        return args.temp_min + 0.5 * (args.temp_max - args.temp_min) * (1.0 + math.cos(phase))
    return args.temp


def mlp(d_in, d_hidden, d_out, dropout=0.0):
    if d_hidden <= 0:                                  # linear head, like the real model's projection layer
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, d_out))
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_out))


@torch.no_grad()
def coco_eval(img_head, txt_head, img, txt, txt2img, img2txt):
    I = F.normalize(img_head(img), dim=-1)
    T = F.normalize(txt_head(txt), dim=-1)
    sims = I @ T.t()                                   # [5000, 25000]
    # image -> text: best rank among the image's 5 captions
    i2t = torch.empty(I.shape[0])
    for i in range(I.shape[0]):
        pos = sims[i, img2txt[i]]
        i2t[i] = (sims[i][None, :] > pos[:, None]).sum(1).min()
    # text -> image: rank of the paired image
    simsT = sims.t()
    correct = simsT[torch.arange(T.shape[0]), txt2img]
    t2i = (simsT > correct[:, None]).sum(1).float()
    r = lambda ranks, k: 100.0 * (ranks < k).float().mean().item()
    out = {'i2t_r1': r(i2t, 1), 'i2t_r5': r(i2t, 5), 'i2t_r10': r(i2t, 10),
           't2i_r1': r(t2i, 1), 't2i_r5': r(t2i, 5), 't2i_r10': r(t2i, 10)}
    out['r_mean'] = sum(out.values()) / 6
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat_dir', required=True)
    ap.add_argument('--loss', choices=['clip', 'sogclr', 'sogclr_fn', 'isogclr'], required=True)
    ap.add_argument('--n_train', type=int, default=0)
    ap.add_argument('--img_tag', default='', help='feature file suffix, e.g. _r50')
    ap.add_argument('--txt_tag', default='', help='feature file suffix, e.g. _mean')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.02)
    ap.add_argument('--hidden', type=int, default=1024, help='0 = linear head')
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--temp', type=float, default=0.01)
    ap.add_argument('--gamma', type=float, default=0.8)
    ap.add_argument('--temp_sched', default='none', choices=['none', 'cosine'])
    ap.add_argument('--temp_min', type=float, default=0.01)
    ap.add_argument('--temp_max', type=float, default=0.05)
    ap.add_argument('--temp_period', type=float, default=10.0)
    ap.add_argument('--fn_threshold', type=float, default=0.9)
    ap.add_argument('--fn_alpha', type=float, default=0.0)
    ap.add_argument('--fn_start_epoch', type=int, default=5)
    ap.add_argument('--fn_topk', type=int, default=2)
    ap.add_argument('--tau_consistent', action='store_true')
    ap.add_argument('--eta', type=float, default=1e-5, help='isogclr: temperature step size')
    ap.add_argument('--rho', type=float, default=8.0, help='isogclr: DRO radius')
    ap.add_argument('--shared_tau', action='store_true', help='isogclr: one learned temperature for all samples')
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
    img = torch.from_numpy(np.load(os.path.join(fd, f'cc3m_img{args.img_tag}.npy')).astype(np.float32))
    txt = torch.from_numpy(np.load(os.path.join(fd, f'cc3m_txt{args.txt_tag}.npy')).astype(np.float32))
    n = min(len(img), len(txt))
    img, txt = img[:n], txt[:n]
    ok_path = os.path.join(fd, f'cc3m_ok{args.img_tag}.npy')
    keep = torch.ones(n, dtype=torch.bool)
    if os.path.exists(ok_path):
        keep = torch.from_numpy(np.load(ok_path)[:n].astype(bool))
    img, txt = img[keep], txt[keep]
    if args.n_train:
        img, txt = img[:args.n_train], txt[:args.n_train]
    n = len(img)

    # standardize inputs with train statistics (helps optimization of the heads)
    im_mu, im_sd = img.mean(0), img.std(0) + 1e-6
    tx_mu, tx_sd = txt.mean(0), txt.std(0) + 1e-6
    img = (img - im_mu) / im_sd
    txt = (txt - tx_mu) / tx_sd

    c_img = (torch.from_numpy(np.load(os.path.join(fd, f'coco_img{args.img_tag}.npy')).astype(np.float32)) - im_mu) / im_sd
    c_txt = (torch.from_numpy(np.load(os.path.join(fd, f'coco_txt{args.txt_tag}.npy')).astype(np.float32)) - tx_mu) / tx_sd
    txt2img = torch.from_numpy(np.load(os.path.join(fd, 'coco_txt2img.npy'))).long()
    img2txt = {int(k): torch.tensor(v) for k, v in json.load(open(os.path.join(fd, 'coco_img2txt.json'))).items()}

    img_head = mlp(img.shape[1], args.hidden, 256, args.dropout)
    txt_head = mlp(txt.shape[1], args.hidden, 256, args.dropout)
    params = list(img_head.parameters()) + list(txt_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = n // args.bs
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))

    if args.loss == 'clip':
        crit = CLIP_Loss(world_size=1, temperature=args.temp)
    elif args.loss == 'isogclr':
        crit = iSogCLR_TC_Loss(N=n, gamma=args.gamma, tau_init=args.temp, bsz=args.bs, rho=args.rho, eta=args.eta,
                               shared_tau=args.shared_tau, tau_consistent=args.tau_consistent, device='cpu')
    elif args.loss == 'sogclr':
        # SogCLR_FN_Loss with threshold > 1 is exactly SogCLR (unit-tested) and also logs the weight scale
        crit = SogCLR_FN_Loss(N=n, gamma=args.gamma, temperature=args.temp, world_size=1, bsz=args.bs,
                              fn_threshold=2.0, device='cpu', tau_consistent=args.tau_consistent)
    else:
        crit = SogCLR_FN_Loss(N=n, gamma=args.gamma, temperature=args.temp, world_size=1, bsz=args.bs,
                              fn_threshold=args.fn_threshold, fn_alpha=args.fn_alpha,
                              fn_start_epoch=args.fn_start_epoch, fn_topk=args.fn_topk, device='cpu',
                              tau_consistent=args.tau_consistent)

    curve, t0 = [], time.time()
    for epoch in range(args.epochs):
        img_head.train(); txt_head.train()
        perm = torch.randperm(n)
        losses, fn_fracs, wmeans = [], [], []
        for s in range(steps_per_epoch):
            ids = perm[s * args.bs:(s + 1) * args.bs]
            if args.temp_sched != 'none':
                crit.temperature = scheduled_temperature(args, epoch + s / steps_per_epoch)
            zi = F.normalize(img_head(img[ids]), dim=-1)
            zt = F.normalize(txt_head(txt[ids]), dim=-1)
            if args.loss == 'clip':
                loss = crit(zi, zt)
            else:
                loss, _, _ = crit(zi, zt, ids, ids, epoch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if args.loss == 'sogclr_fn':
                fn_fracs.append(crit.last_fn_frac)
            if hasattr(crit, 'last_wmean'):
                wmeans.append(crit.last_wmean)
        rec = {'epoch': epoch + 1, 'loss': float(np.mean(losses)),
               'fn_frac': float(np.mean(fn_fracs)) if fn_fracs else None,
               'tau': float(getattr(crit, 'last_tau', getattr(crit, 'temperature', args.temp))),
               'wmean': float(np.mean(wmeans)) if wmeans else None}
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            img_head.eval(); txt_head.eval()
            rec.update(coco_eval(img_head, txt_head, c_img, c_txt, txt2img, img2txt))
        curve.append(rec)
        msg = f"ep {epoch + 1:2d} loss {rec['loss']:.4f}"
        if rec['fn_frac'] is not None:
            msg += f" fn_frac {rec['fn_frac']:.4f}"
        if 'r_mean' in rec:
            msg += f" | i2t R@1 {rec['i2t_r1']:.2f} t2i R@1 {rec['t2i_r1']:.2f} r_mean {rec['r_mean']:.2f}"
        print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump({'config': vars(args), 'n_train': n, 'final': curve[-1], 'curve': curve,
               'seconds': time.time() - t0}, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
