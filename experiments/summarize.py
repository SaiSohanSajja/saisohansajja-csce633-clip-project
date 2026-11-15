"""
Collect MS-COCO results from every run into one table.
Run from the repo root:   python experiments/summarize.py
Reads output/<run>/eval_30/coco_log.txt (written by the eval step in train.slurm).
Also reports the average fn_frac during training for sogclr_fn runs (check the threshold is sane).
Writes output/results.csv and prints a markdown table you can paste into the report.
"""
import csv
import glob
import json
import os
import re

rows = []
for log in sorted(glob.glob(os.path.join('output', '*', 'eval_*', 'coco_log.txt'))):
    run = log.split(os.sep)[1]
    ckpt = log.split(os.sep)[2].replace('eval_', '')
    res = None
    for line in open(log):
        if line.startswith('{'):
            res = json.loads(line)          # keep the last eval in the file
    if res is None:
        continue

    # average fraction of negatives flagged as false negatives (sogclr_fn only)
    fn = ''
    train_log = os.path.join('output', run, 'coco_log.txt')
    if os.path.exists(train_log):
        vals = []
        for line in open(train_log):
            if line.startswith('{'):
                v = json.loads(line).get('train_fn_frac')
                if v is not None:
                    vals.append(float(v))
        if vals:
            fn = f"{100 * vals[-1]:.2f}%"

    rows.append({
        'run': run, 'epoch': ckpt,
        'i2t_R1': round(res['val_txt_r1'], 2), 't2i_R1': round(res['val_img_r1'], 2),
        'i2t_R5': round(res['val_txt_r5'], 2), 't2i_R5': round(res['val_img_r5'], 2),
        'r_mean': round(res['val_r_mean'], 2), 'fn_frac_last_epoch': fn,
    })

if not rows:
    print("No results yet (looked for output/*/eval_*/coco_log.txt).")
    raise SystemExit

with open(os.path.join('output', 'results.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

cols = list(rows[0].keys())
print('| ' + ' | '.join(cols) + ' |')
print('|' + '---|' * len(cols))
for r in rows:
    print('| ' + ' | '.join(str(r[c]) for c in cols) + ' |')
print("\nSaved output/results.csv")
