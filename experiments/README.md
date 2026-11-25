# Running the experiments (TAMU HPRC or any Slurm GPU cluster)

Total hands-on time: about 15 minutes. The rest is waiting for jobs.

## 1. Upload the code (once)

From your laptop (PowerShell), with the TAMU VPN on if required:

```
scp -r "c:\Sohan\TAMU\Sem1\Machine Learning\Project\code" NETID@grace.hprc.tamu.edu:/scratch/user/NETID/clip_project
```

Or use the HPRC OnDemand portal file upload. Put it in **$SCRATCH**, not home: data plus checkpoints need roughly 30 GB+.

## 2. Setup (once, on the login node, takes ~30 min for downloads)

```
cd $SCRATCH/clip_project
module load Anaconda3        # HPRC only, if conda is not found
bash experiments/setup.sh
```

It ends by running the CPU unit tests. If `gdown` fails (Google Drive quota), download the 3 files in a browser,
upload them to `downloads/`, and rerun `setup.sh`.

## 3. Submit all runs

```
bash experiments/submit_all.sh
```

This submits 6 jobs in priority order:

- Tier 1 (main claim): `clip_base`, `sogclr_base`, `sogclr_tcos_g02`, `sogclr_tcos_tc_g02`.
  The last two differ only in `--tau_consistent`; that gap is our novelty.
- Tier 2 (same pair at gamma 0.8): `sogclr_tcos`, `sogclr_tcos_tc`. The CPU proxy predicts a smaller gap here.

Each trains 30 epochs, then evaluates on MS-COCO automatically. If the allocation is tight, run tier 1 only.
Tier 3 (second seed) is commented out; enable it if there is budget left.

## 4. Sanity check after ~2 hours

Once `sogclr_fn_t50` passes epoch 5, check how many negatives it flags:

```
grep -o "fn_frac: [0-9.]*" logs/sogclr_fn_t50.*.out | tail -3
```

- Healthy: roughly 0.005 to 0.05 (0.5% to 5% of negatives).
- 0.000: threshold too high, nothing happens. Try `--fn_threshold 0.4` or `0.3`.
- Near 0.016 for every step: the top-2 cap is always hit (2/127), meaning the threshold is too low.

## 5. Results

```
python experiments/summarize.py
```

Prints a markdown table (image-to-text R@1, text-to-image R@1, R@5, r_mean) and writes `output/results.csv`.
Copy that table back to Claude or into the report.

## Flags added in this branch

| flag | meaning | default |
|---|---|---|
| `--ita_type sogclr_fn` | SogCLR with false-negative-aware weighting (novelty) | |
| `--fn_threshold` | intra-modal cosine above which a negative counts as a likely false negative | 0.9 |
| `--fn_alpha` | weight kept for flagged negatives (0 = drop) | 0.0 |
| `--fn_start_epoch` | epoch where flagging turns on | 5 |
| `--fn_topk` | max negatives flagged per anchor (safety cap) | 2 |
| `--tau_consistent` | tau-consistent SogCLR memory (novelty; use with `--temp_sched cosine`) | off |
| `--temp_sched cosine` | cosine temperature schedule between `--temp_min` and `--temp_max` with `--temp_period` epochs | none |
| `--save_every` | save checkpoint every N epochs (last always saved) | 1 |
| `--momentum` | was missing; needed by `--opt sgd` / `momentum` | 0.9 |
