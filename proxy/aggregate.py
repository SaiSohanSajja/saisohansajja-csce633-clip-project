"""
Aggregate proxy results: mean +- std over seeds, as a markdown table and a JSON file for plotting.
Usage (from repo root):  python proxy/aggregate.py
"""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

res_dir = 'proxy/results'
runs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(res_dir, '*_s*.json'))):
    name = re.sub(r'_s\d+\.json$', '', os.path.basename(f))
    runs[name].append(json.load(open(f)))

metrics = ['i2t_r1', 't2i_r1', 'i2t_r5', 't2i_r5', 'r_mean']
summary = {}
for name, rs in runs.items():
    s = {'n_seeds': len(rs)}
    for m in metrics:
        v = np.array([r['final'][m] for r in rs])
        s[m] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
    fn = [r['final'].get('fn_frac') for r in rs if r['final'].get('fn_frac') is not None]
    s['fn_frac'] = float(np.mean(fn)) if fn else None
    # learning curve (mean over seeds) for r_mean
    ep = [c['epoch'] for c in rs[0]['curve'] if 'r_mean' in c]
    s['curve_epochs'] = ep
    s['curve_r_mean'] = [float(np.mean([[c['r_mean'] for c in r['curve'] if 'r_mean' in c][k] for r in rs]))
                         for k in range(len(ep))]
    s['minutes_per_run'] = float(np.mean([r['seconds'] for r in rs]) / 60)
    summary[name] = s

order = ['clip', 'clip_tcos', 'sogclr', 'sogclr_tcos', 'sogclr_fn', 'sogclr_fn_soft', 'sogclr_fn_tcos']
order = [o for o in order if o in summary] + [o for o in summary if o not in order]
print('| run | seeds | img->txt R@1 | txt->img R@1 | img->txt R@5 | txt->img R@5 | r_mean | fn_frac |')
print('|---|---|---|---|---|---|---|---|')
for name in order:
    s = summary[name]
    cells = [f"{s[m][0]:.2f} ± {s[m][1]:.2f}" for m in metrics]
    fn = f"{100 * s['fn_frac']:.2f}%" if s['fn_frac'] is not None else ''
    print(f"| {name} | {s['n_seeds']} | " + ' | '.join(cells) + f" | {fn} |")

json.dump({'order': order, 'summary': summary}, open(os.path.join(res_dir, 'summary.json'), 'w'), indent=1)
print(f"\nSaved {res_dir}/summary.json")
