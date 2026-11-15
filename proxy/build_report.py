"""
Fill report/report_template.html with proxy results -> report/fn_sogclr_report.html
Usage (from repo root):  python proxy/build_report.py --template ../report/report_template.html --out ../report/fn_sogclr_report.html
"""
import argparse
import datetime
import glob
import json
import os
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument('--template', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--fn_threshold', default='')
args = ap.parse_args()

summ = json.load(open('proxy/results/summary.json'))
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
any_run = json.load(open(sorted(glob.glob('proxy/results/sogclr_s*.json'))[0]))
cfg, n_train = any_run['config'], any_run['n_train']
mins = sum(s['minutes_per_run'] for s in summ['summary'].values()) / len(summ['summary'])

# threshold sweep (single seed) for the calibration table
rows = []
for f in sorted(glob.glob('proxy/results/sweep/*.json')):
    r = json.load(open(f))
    c, fin = r['config'], r['final']
    fn = {x['epoch']: x['fn_frac'] for x in r['curve'] if x.get('fn_frac') is not None}
    rows.append([f"{c['fn_threshold']:.2f}", f"{100 * fn[10]:.2f}%", f"{100 * fn[max(fn)]:.2f}%", f"{fin['i2t_r1']:.2f}", f"{fin['t2i_r1']:.2f}", f"{fin['r_mean']:.2f}"])
rows.sort(key=lambda r: float(r[0]))

thr = args.fn_threshold or str(summ['summary'].get('sogclr_fn', {}).get('thr', ''))
meta = {
    'date': datetime.date.today().strftime('%B %d, %Y'),
    'commit': commit,
    'setup': (f"Encoders frozen (ImageNet ResNet-18 at 160 px; pretrained DistilBERT, mean-pooled over tokens); only the two linear "
              f"projection heads to 256-d are trained, like the real model's projection layers. {n_train:,} CC3M pairs, batch {cfg['bs']}, τ = {cfg['temp']}, γ = {cfg['gamma']}, "
              f"AdamW lr {cfg['lr']} with cosine decay, {cfg['epochs']} epochs, 3 seeds per configuration, "
              f"about {mins:.0f} min per run on a laptop CPU. All losses are the exact classes used by <code>clip.py</code>. "
              f"SogCLR-FN uses θ = {thr}, α = 0, k = 2, flagging from epoch 5. Scores are on the MS-COCO 5k split the course uses, "
              f"with the final checkpoint (no early stopping)."),
    'caveat': ("<strong>Read these as a direction, not the final numbers.</strong> Frozen encoders, ResNet-18 and a quarter of the data "
               "put absolute scores well below the end-to-end GPU runs (the team's full SogCLR is about 12–13% R@1). "
               "What carries over is the comparison between losses under identical conditions. The graded numbers come from "
               "<code>experiments/submit_all.sh</code>."),
    'headline_note': ("Δ is in percentage points of recall. ± values on this page are one standard deviation over 3 seeds; "
                      "a gap smaller than roughly two of them should not be treated as real."),
    'next_threshold': (f"Use θ = {thr} for the GPU runs, chosen from the flag rate on training batches, not from COCO scores. "
                       "Check <code>fn_frac</code> in the job log after epoch 5 (README, step 4)."),
    'footer': ("Generated from <code>proxy/results/*.json</code> by <code>proxy/build_report.py</code>. Reproduce with "
               "<code>proxy/extract_features.py</code>, <code>proxy/run_all.py</code>, <code>proxy/aggregate.py</code>."),
}
calib = {
    'text': ("Single-seed sweep over the threshold θ (seed 0). The flag rate is the share of in-batch negatives down-weighted, "
             "averaged over an epoch. It falls during training as the embedding space spreads out. The rule fixed in advance: take the "
             "highest flag rate that stays under the top-2 cap (2 of 127 negatives, 1.6%). That gives θ = 0.5. It also has the best "
             "COCO score in this sweep, so the main-grid gain may be slightly optimistic; the differences across θ are small."),
    'cols': ['θ', 'flagged, epoch 10', 'flagged, epoch 30', 'img→txt R@1', 'txt→img R@1', 'mean recall'],
    'rows': rows,
}
S = summ['summary']
def d(a, b, m='r_mean'):
    return S[a][m][0] - S[b][m][0]
def pm(a, m='r_mean'):
    return f"{S[a][m][0]:.2f} ± {S[a][m][1]:.2f}"
meta['findings'] = [
    f"<strong>SogCLR beats CLIP</strong> under identical conditions: mean recall {pm('sogclr')} vs {pm('clip')} "
    f"(+{d('sogclr', 'clip'):.2f} points, +{100 * d('sogclr', 'clip') / S['clip']['r_mean'][0]:.0f}%).",
    f"<strong>The cosine temperature schedule is a consistent gain.</strong> It adds +{d('sogclr_tcos', 'sogclr'):.2f} to SogCLR "
    f"and +{d('clip_tcos', 'clip'):.2f} to CLIP, several times the seed-to-seed spread, and improves both retrieval directions.",
    f"<strong>False-negative weighting is neutral in this proxy.</strong> SogCLR-FN scores {pm('sogclr_fn')} vs SogCLR {pm('sogclr')} "
    f"({d('sogclr_fn', 'sogclr'):+.2f}); text-to-image R@1 moves {d('sogclr_fn', 'sogclr', 't2i_r1'):+.2f} and image-to-text "
    f"{d('sogclr_fn', 'sogclr', 'i2t_r1'):+.2f}, both within noise. It flags only {100 * S['sogclr_fn']['fn_frac']:.2f}% of negatives by the "
    f"last epoch: with frozen encoders few pairs become confident near-duplicates, so there is little for it to act on.",
    f"<strong>Combining both gives the best score</strong>, {pm('sogclr_fn_tcos')}, essentially tied with SogCLR + cosine τ "
    f"({pm('sogclr_tcos')}). Soft down-weighting (α = 0.5) behaves like hard removal.",
    "<strong>For the GPU runs:</strong> keep both ideas. End-to-end training moves the encoders, which is where near-duplicate "
    "pairs should become visible to the detector; the proxy cannot test that. If false-negative weighting stays neutral at full "
    "scale, the cosine temperature schedule on SogCLR is the fallback novelty, with this proxy as supporting evidence.",
]
meta['headline_note'] = ("Mean recall is the average of R@1, R@5 and R@10 in both directions, in percent. Δ is in points. "
                         "± values on this page are one standard deviation over 3 seeds; a gap smaller than about two of them "
                         "should not be treated as real.")
data = {'order': summ['order'], 'summary': summ['summary'], 'meta': meta, 'calibration': calib}
html = open(args.template, encoding='utf-8').read().replace('__DATA__', json.dumps(data).replace('</', '<\\/'))
open(args.out, 'w', encoding='utf-8').write(html)
print('wrote', args.out)
