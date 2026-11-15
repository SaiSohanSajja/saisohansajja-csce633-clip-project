"""
Proxy experiment, step 1: extract frozen encoder features once (CPU friendly).

Image: timm ResNet (ImageNet pretrained, as with --init_model), global-pooled. Default resnet50; the CPU proxy used
       resnet18 at 160px because this laptop runs ResNet-50 at only ~8 img/s.
Text:  DistilBERT (pretrained) first-token hidden state, 768-d, max_length 30 (same as clip.py).

Usage (from repo root):
  python proxy/extract_features.py --data_root ../data --split coco
  python proxy/extract_features.py --data_root ../data --split cc3m --limit 100000
Writes <data_root>/features/<split>_img.npy, <split>_txt.npy (+ coco_txt2img.npy, coco_img2txt.json).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


class ImageList(Dataset):
    def __init__(self, paths, res):
        self.paths = paths
        self.res = res
        self.tf = transforms.Compose([
            transforms.Resize((res, res), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i])
            img.draft('RGB', (2 * self.res, 2 * self.res))   # JPEG: decode at reduced size (much faster)
            img = img.convert('RGB')
            return self.tf(img), 1
        except Exception:
            return self.tf(Image.new('RGB', (64, 64))), 0   # unreadable image: placeholder, flagged 0


@torch.no_grad()
def encode_images(paths, res, bs, workers, arch):
    import timm
    model = timm.create_model(arch, pretrained=True, num_classes=0).eval().to(memory_format=torch.channels_last)
    dl = DataLoader(ImageList(paths, res), batch_size=bs, num_workers=workers)
    feats, ok, t0 = [], [], time.time()
    for k, (x, good) in enumerate(dl):
        feats.append(model(x.to(memory_format=torch.channels_last)).half().numpy())
        ok.append(good.numpy())
        if k % 20 == 0:
            done = (k + 1) * bs
            print(f"  images {min(done, len(paths))}/{len(paths)}  {done / (time.time() - t0):.1f} img/s", flush=True)
    return np.concatenate(feats), np.concatenate(ok)


@torch.no_grad()
def encode_texts(texts, bs=256, pool='cls'):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    model = AutoModel.from_pretrained('distilbert-base-uncased').eval()
    # Pad each batch only to its longest caption (sorted by length). With the attention mask this gives the
    # same first-token output as padding to 30, but is several times faster on CPU.
    lengths = [len(x) for x in tok(texts, truncation=True, max_length=30)['input_ids']]
    order = np.argsort(lengths)
    out = np.zeros((len(texts), model.config.dim), dtype=np.float16)
    for k, i in enumerate(range(0, len(texts), bs)):
        idx = order[i:i + bs]
        t = tok([texts[j] for j in idx], padding='longest', truncation=True, max_length=30, return_tensors='pt')
        h = model(t.input_ids, attention_mask=t.attention_mask).last_hidden_state
        if pool == 'mean':   # average over real tokens: a much better sentence summary for a frozen encoder
            m = t.attention_mask.unsqueeze(-1).float()
            h0 = (h * m).sum(1) / m.sum(1)
        else:                # first token, as in clip.py
            h0 = h[:, 0, :]
        out[idx] = h0.half().numpy()
        if k % 10 == 0:
            print(f"  texts {i + len(idx)}/{len(texts)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--split', choices=['cc3m', 'coco'], required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--res', type=int, default=224)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--image_model', default='resnet50')
    ap.add_argument('--skip_text', action='store_true', help='reuse existing <split>_txt.npy')
    ap.add_argument('--skip_images', action='store_true')
    ap.add_argument('--text_pool', default='cls', choices=['cls', 'mean'])
    ap.add_argument('--tag', default='', help='suffix for output files, e.g. _r50 -> cc3m_img_r50.npy')
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    if args.threads:
        torch.set_num_threads(args.threads)

    out_dir = os.path.join(args.data_root, 'features')
    os.makedirs(out_dir, exist_ok=True)

    if args.split == 'coco':
        ann = json.load(open(os.path.join(args.data_root, 'clip_train', 'coco_val.json')))
        root = os.path.join(args.data_root, 'datasets', 'mscoco_val', 'mscoco_val2014_subset_5k')
        paths = [os.path.join(root, a['image']) for a in ann]
        texts, txt2img, img2txt = [], [], {}
        for i, a in enumerate(ann):
            img2txt[i] = []
            for c in a['caption']:
                img2txt[i].append(len(texts))
                txt2img.append(i)
                texts.append(c)
        np.save(os.path.join(out_dir, 'coco_txt2img.npy'), np.array(txt2img))
        json.dump(img2txt, open(os.path.join(out_dir, 'coco_img2txt.json'), 'w'))
    else:
        ann = json.load(open(os.path.join(args.data_root, 'clip_train', 'cc3m_train_subset.json')))
        if args.limit:
            ann = ann[:args.limit]
        root = os.path.join(args.data_root, 'datasets', 'cc3m_subset_100k')
        paths = [os.path.join(root, a['image']) for a in ann]
        texts = [a['caption'] for a in ann]

    print(f"{args.split}: {len(paths)} images, {len(texts)} captions")
    t0 = time.time()
    if not args.skip_text:
        txt = encode_texts(texts, pool=args.text_pool)
        np.save(os.path.join(out_dir, f'{args.split}_txt{args.tag}.npy'), txt)
        print(f"text done in {time.time() - t0:.0f}s", flush=True)
    if args.skip_images:
        return
    t0 = time.time()
    img, ok = encode_images(paths, args.res, args.bs, args.workers, args.image_model)
    np.save(os.path.join(out_dir, f'{args.split}_img{args.tag}.npy'), img)
    np.save(os.path.join(out_dir, f'{args.split}_ok{args.tag}.npy'), ok)
    print(f"images done in {time.time() - t0:.0f}s, unreadable: {int((ok == 0).sum())}")


if __name__ == '__main__':
    main()
