"""
Run the proxy experiment grid (configs x seeds), skipping runs that already have results.
Usage (from repo root):  python proxy/run_all.py --feat_dir ../data/features [--only name1,name2]
"""
import argparse
import os
import subprocess
import sys

CONFIGS = {
    # name: extra args for train_heads.py
    'clip':            ['--loss', 'clip'],
    'sogclr':          ['--loss', 'sogclr'],
    'sogclr_fn':       ['--loss', 'sogclr_fn', '--fn_threshold', 'FN_T', '--fn_alpha', '0.0'],
    'sogclr_fn_soft':  ['--loss', 'sogclr_fn', '--fn_threshold', 'FN_T', '--fn_alpha', '0.5'],
    'sogclr_tcos':     ['--loss', 'sogclr', '--temp_sched', 'cosine'],
    'sogclr_fn_tcos':  ['--loss', 'sogclr_fn', '--fn_threshold', 'FN_T', '--fn_alpha', '0.0', '--temp_sched', 'cosine'],
    'clip_tcos':       ['--loss', 'clip', '--temp_sched', 'cosine'],
    # novelty 3: tau-consistent SogCLR memory (fixes stale running max under a tau schedule)
    'sogclr_tcos_tc':  ['--loss', 'sogclr', '--temp_sched', 'cosine', '--tau_consistent'],
    'sogclr_fn_tcos_tc': ['--loss', 'sogclr_fn', '--fn_threshold', 'FN_T', '--fn_alpha', '0.0', '--temp_sched', 'cosine', '--tau_consistent'],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat_dir', required=True)
    ap.add_argument('--out_dir', default='proxy/results')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--fn_threshold', default='0.9')
    ap.add_argument('--only', default='')
    ap.add_argument('--extra', default='', help='extra args passed to every run, e.g. "--n_train 40000"')
    args = ap.parse_args()

    names = args.only.split(',') if args.only else list(CONFIGS)
    for name in names:
        for seed in args.seeds.split(','):
            out = os.path.join(args.out_dir, f'{name}_s{seed}.json')
            if os.path.exists(out):
                print(f'skip {out}')
                continue
            cfg = [a.replace('FN_T', args.fn_threshold) for a in CONFIGS[name]]
            cmd = [sys.executable, 'proxy/train_heads.py', '--feat_dir', args.feat_dir, '--seed', seed,
                   '--out', out] + cfg + args.extra.split()
            print('RUN', name, 'seed', seed, flush=True)
            subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
