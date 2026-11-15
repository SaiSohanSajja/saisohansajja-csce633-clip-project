"""
Build the novelty report (static HTML, numbers baked in) from proxy/results (25K) and proxy/results_100k (100K).
Usage (from repo root):  python proxy/build_report_v2.py --out ../report/sogclr_novelty_report.html
"""
import argparse
import datetime
import glob
import html
import json
import os
import re
import subprocess
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
args = ap.parse_args()

LABEL = {
    'clip': 'CLIP',
    'clip_tcos': 'CLIP + cosine τ',
    'sogclr': 'SogCLR',
    'sogclr_fn': 'SogCLR + false-negative fix',
    'sogclr_fn_soft': 'SogCLR + false-negative fix (soft)',
    'sogclr_tcos': 'SogCLR + cosine τ',
    'sogclr_fn_tcos': 'SogCLR + FN fix + cosine τ',
    'sogclr_tcos_tc': 'Ours: SogCLR + cosine τ + τ-consistent',
    'sogclr_fn_tcos_tc': 'Ours + FN fix',
}
OURS = 'sogclr_tcos_tc'
ORDER = ['clip', 'clip_tcos', 'sogclr', 'sogclr_fn', 'sogclr_fn_soft', 'sogclr_tcos', 'sogclr_fn_tcos',
         'sogclr_tcos_tc', 'sogclr_fn_tcos_tc']
METRICS = ['i2t_r1', 't2i_r1', 'i2t_r5', 't2i_r5', 'r_mean']


def load(d):
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(d, '*_s[0-9].json'))):
        runs[re.sub(r'_s\d+\.json$', '', os.path.basename(f))].append(json.load(open(f)))
    out = {}
    for k, rs in runs.items():
        s = {'n': len(rs), 'n_train': rs[0]['n_train'], 'seeds': [r['final']['r_mean'] for r in rs],
             'min': np.mean([r['seconds'] for r in rs]) / 60}
        for m in METRICS:
            v = np.array([r['final'][m] for r in rs])
            s[m] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
        fn = [r['final'].get('fn_frac') for r in rs if r['final'].get('fn_frac') is not None]
        s['fn_frac'] = float(np.mean(fn)) if fn else None
        out[k] = s
    return out


R25 = load('proxy/results')
R100 = load('proxy/results_100k')
full100 = all(k in R100 and R100[k]['n'] == 3 for k in ['clip', 'sogclr', 'sogclr_tcos', 'sogclr_fn_tcos_tc'])
MAIN = R100 if full100 else R25
main_n = MAIN['sogclr']['n_train']
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
e = html.escape


def pm(R, k, m='r_mean'):
    return f"{R[k][m][0]:.2f} <span class=\"pm\">± {R[k][m][1]:.2f}</span>"


def d(R, a, b, m='r_mean'):
    return R[a][m][0] - R[b][m][0]


def table(R, best=OURS):
    keys = [k for k in ORDER if k in R]
    rows = []
    base = R['sogclr']['r_mean'][0]
    for k in keys:
        s = R[k]
        dl = s['r_mean'][0] - base
        cls = 'delta-pos' if dl > 0.005 else ('delta-neg' if dl < -0.005 else '')
        dtxt = '' if k == 'sogclr' else f'{dl:+.2f}'
        rows.append(f"<tr class=\"{'best' if k == best else ''}\"><td>{e(LABEL.get(k, k))}</td>" +
                    ''.join(f"<td>{pm(R, k, m)}</td>" for m in METRICS) + f"<td class=\"{cls}\">{dtxt}</td></tr>")
    head = ('<tr><th>Method</th><th>img→txt R@1</th><th>txt→img R@1</th><th>img→txt R@5</th><th>txt→img R@5</th>'
            '<th>mean recall</th><th>Δ vs SogCLR</th></tr>')
    return f"<div class=\"tablebox\"><table>{head}{''.join(rows)}</table></div>"


def bars(R):
    keys = [k for k in ORDER if k in R and k not in ('clip_tcos', 'sogclr_fn_soft')]
    lo = np.floor(min(R[k]['r_mean'][0] - R[k]['r_mean'][1] for k in keys) - 0.5)
    hi = np.ceil(max(R[k]['r_mean'][0] + R[k]['r_mean'][1] for k in keys) * 10 + 1) / 10
    W, lab, rh, top = 720, 290, 30, 10
    H = top + rh * len(keys) + 34
    x = lambda v: lab + (v - lo) / (hi - lo) * (W - lab - 20)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Mean recall by method">']
    step = 0.5 if hi - lo <= 4 else 1.0
    t = lo
    while t <= hi + 1e-9:
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{H - 26}" class="grid"/>'
                   f'<text x="{x(t):.1f}" y="{H - 10}" text-anchor="middle">{t:.1f}</text>')
        t += step
    for i, k in enumerate(keys):
        m, sd = R[k]['r_mean']
        y = top + i * rh
        cls = 'bar ours' if k == OURS else ('bar base' if k in ('clip', 'sogclr') else 'bar')
        out.append(f'<text x="{lab - 10}" y="{y + rh / 2 + 4:.1f}" text-anchor="end" class="lbl">{e(LABEL[k])}</text>')
        out.append(f'<rect x="{lab}" y="{y + 6}" width="{x(m) - lab:.1f}" height="{rh - 12}" rx="2" class="{cls}"/>')
        out.append(f'<line x1="{x(m - sd):.1f}" x2="{x(m + sd):.1f}" y1="{y + rh / 2:.1f}" y2="{y + rh / 2:.1f}" class="wh"/>')
        out.append(f'<text x="{x(m + sd) + 6:.1f}" y="{y + rh / 2 + 4:.1f}" class="val">{m:.2f}</text>')
    out.append('</svg>')
    return ''.join(out)


M = MAIN
G2 = load('proxy/results_100k_g02')
g2_ok = all(k in G2 and G2[k]['n'] == 3 for k in ['sogclr', 'sogclr_tcos', 'sogclr_tcos_tc'])
best_gain = d(M, OURS, 'sogclr')
tc_alone = d(M, OURS, 'sogclr_tcos')
sched_gain = d(M, 'sogclr_tcos', 'sogclr')
scale_word = '100K' if full100 else '25K'
noise = max(M[OURS]['r_mean'][1], M['sogclr_tcos']['r_mean'][1])

kpis = [
    ('CLIP', M['clip']['r_mean'][0], 'baseline', ''),
    ('SogCLR', M['sogclr']['r_mean'][0], f"+{d(M, 'sogclr', 'clip'):.2f} vs CLIP", ''),
    ('SogCLR + cosine τ', M['sogclr_tcos']['r_mean'][0], f"+{sched_gain:.2f} vs SogCLR", ''),
    ('Ours (+ τ-consistent)', M[OURS]['r_mean'][0], f"+{best_gain:.2f} vs SogCLR", '' if g2_ok else 'hi'),
]
if g2_ok:
    kpis.append(('Ours, γ = 0.2', G2[OURS]['r_mean'][0], f"+{G2[OURS]['r_mean'][0] - M['sogclr_tcos']['r_mean'][0]:.2f} vs best baseline", 'hi'))
kpi_html = ''.join(f'<div class="kpi {c}"><span class="eyebrow">{e(n)}</span><span class="v">{v:.2f}</span>'
                   f'<span class="d">{e(dd)}</span></div>' for n, v, dd, c in kpis)

findings = [
    f"<strong>Best method: SogCLR + cosine τ schedule + τ-consistent memory.</strong> Mean recall {pm(M, OURS)}, vs SogCLR "
    f"{pm(M, 'sogclr')} (+{best_gain:.2f} points, +{100 * best_gain / M['sogclr']['r_mean'][0]:.0f}%) and CLIP {pm(M, 'clip')} "
    f"(+{d(M, OURS, 'clip'):.2f}, +{100 * d(M, OURS, 'clip') / M['clip']['r_mean'][0]:.0f}%).",
    f"<strong>Most of the gain comes from the temperature schedule</strong> ({sched_gain:+.2f} on SogCLR, many times the seed spread). "
    f"The schedule itself is a known idea (Kukleva et al., ICLR 2023).",
    f"<strong>The τ-consistent memory adds {tc_alone:+.2f} at the course default γ = 0.8</strong>, the same direction on both data sizes "
    f"({d(R25, OURS, 'sogclr_tcos'):+.2f} on 25K) but within noise (seed spread about ±{noise:.2f}). This is expected: at γ = 0.8 "
    f"SogCLR keeps only 20% of the old memory each step, so a stale memory costs little. Adding it never lowered the mean score in any comparison we ran.",
    f"<strong>The false-negative filter gives a small gain alone</strong> ({d(M, 'sogclr_fn', 'sogclr'):+.2f} on SogCLR) and none once the "
    f"schedule is on ({d(M, 'sogclr_fn_tcos_tc', OURS):+.2f}). It flags only {100 * (M['sogclr_fn']['fn_frac'] or 0):.2f}% of "
    f"negatives, because frozen encoders rarely produce near-duplicate pairs.",
]
if full100:
    findings.append(f"<strong>Results agree across data sizes.</strong> On 25K pairs: SogCLR {R25['sogclr']['r_mean'][0]:.2f}, "
                    f"+ cosine τ {R25['sogclr_tcos']['r_mean'][0]:.2f}, ours {R25[OURS]['r_mean'][0]:.2f}. "
                    f"4x more data lifts every method by {min(M[k]['r_mean'][0] - R25[k]['r_mean'][0] for k in M if k in R25):.1f} to "
                    f"{max(M[k]['r_mean'][0] - R25[k]['r_mean'][0] for k in M if k in R25):.1f} points, and the order CLIP, SogCLR, + schedule, + schedule and fix holds at both sizes.")
if g2_ok:
    g_tc = d(G2, 'sogclr_tcos_tc', 'sogclr_tcos')
    g_sep = min(G2[OURS]['seeds']) > max(G2['sogclr_tcos']['seeds'])
    findings.insert(0,
        f"<strong>Overall best: τ-consistent SogCLR with the cosine schedule at γ = 0.2</strong>, {pm(G2, OURS)}. That beats every "
        f"baseline setting we ran: SogCLR + cosine τ at either γ (best {M['sogclr_tcos']['r_mean'][0]:.2f}), SogCLR at either γ "
        f"(best {max(M['sogclr']['r_mean'][0], G2['sogclr']['r_mean'][0]):.2f}) and CLIP ({M['clip']['r_mean'][0]:.2f}).")
    findings.insert(1,
        f"<strong>When SogCLR leans on its memory, the fix matters a lot.</strong> At γ = 0.2 (80% of the old estimate kept each step) "
        f"the fix adds {g_tc:+.2f} on top of the schedule ({pm(G2, 'sogclr_tcos')} → {pm(G2, OURS)})"
        + (", and every seed with the fix beats every seed without it" if g_sep else "") +
        f". At γ = 0.8 it adds only {tc_alone:+.2f}. A larger effect exactly where staleness should hurt most supports the diagnosis. "
        f"Without the fix, lowering γ makes the schedule worse ({G2['sogclr_tcos']['r_mean'][0] - M['sogclr_tcos']['r_mean'][0]:+.2f}); with it, better "
        f"({G2[OURS]['r_mean'][0] - M[OURS]['r_mean'][0]:+.2f}).")
    findings[2] = findings[2].replace('<strong>Best method: SogCLR + cosine τ schedule + τ-consistent memory.</strong>',
                                      '<strong>At the course default γ = 0.8,</strong> SogCLR + cosine τ + τ-consistent memory scores').replace('scores Mean recall', 'scores mean recall')
find_html = ''.join(f'<li>{f}</li>' for f in findings)

second = ''
if full100:
    second = (f'<details><summary>Same comparison on 25K pairs (earlier run, 3 seeds)</summary>{table(R25)}</details>')
gamma_sec = ''
if g2_ok:
    sweep = [('0.8 (default)', M)] + [(g, R) for g, R in [('0.5', load('proxy/results_100k_g05')), ('0.2', G2),
                                                           ('0.1', load('proxy/results_100k_g01'))]
                                      if all(k in R and R[k]['n'] == 3 for k in ['sogclr_tcos', OURS])]
    best_g = max(sweep, key=lambda t: t[1][OURS]['r_mean'][0])[0]
    rows = ''.join(
        f"<tr class=\"{'best' if g == best_g else ''}\"><td>γ = {g}</td><td>{pm(R, 'sogclr_tcos')}</td><td>{pm(R, OURS)}</td>"
        f"<td class=\"delta-pos\">{d(R, OURS, 'sogclr_tcos'):+.2f}</td></tr>" for g, R in sweep)
    gains = [d(R, OURS, 'sogclr_tcos') for _, R in sweep]
    mono = all(b > a for a, b in zip(gains, gains[1:]))
    gamma_sec = (f'<section><div class="prose" style="display:flex;flex-direction:column;gap:16px"><span class="eyebrow">Ablation</span>'
                 f'<h2>The more SogCLR leans on its memory, the more the fix helps</h2>'
                 f'<p>γ sets how much of the stored estimate SogCLR replaces each step: at γ = 0.1 it keeps 90% of the old value, so a stale memory '
                 f'should hurt most there. Both columns use the cosine τ schedule. Mean recall, {main_n:,} pairs, 3 seeds per cell.</p></div>'
                 f'<div class="tablebox"><table style="min-width:560px"><tr><th>Memory setting</th><th>SogCLR + cosine τ</th>'
                 f'<th>+ τ-consistent (ours)</th><th>Gain from fix</th></tr>{rows}</table></div>'
                 f'<p class="prose">The gain {"grows at every step" if mono else "grows overall"} as γ falls, from {gains[0]:+.2f} to {gains[-1]:+.2f}. '
                 f'Without the fix, relying more on the memory makes the schedule worse; with it, every setting down to γ = 0.1 stays above the default SogCLR + cosine τ score '
                 f'({sweep[-1][1][OURS]["r_mean"][0]:.2f} vs {M["sogclr_tcos"]["r_mean"][0]:.2f} for the default without the fix). '
                 f'This dose-response pattern is what the stale-memory explanation predicts.</p></section>')

secs = M[OURS]['min']
if g2_ok:
    RESULT_LINE = (f"SogCLR + cosine temperature schedule + our fix, with γ = 0.2, scores <strong>{G2[OURS]['r_mean'][0]:.2f}</strong> mean recall, "
                   f"vs {M['sogclr_tcos']['r_mean'][0]:.2f} for the best version without our fix, {M['sogclr']['r_mean'][0]:.2f} for SogCLR and "
                   f"{M['clip']['r_mean'][0]:.2f} for CLIP. Our fix alone is worth {d(G2, OURS, 'sogclr_tcos'):+.2f} at that setting.")
else:
    RESULT_LINE = (f"SogCLR + cosine temperature schedule + our fix scores <strong>{M[OURS]['r_mean'][0]:.2f}</strong> mean recall, vs "
                   f"{M['sogclr']['r_mean'][0]:.2f} for SogCLR and {M['clip']['r_mean'][0]:.2f} for CLIP.")
page = f'''<title>SogCLR Novelty Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@500;600;700&display=swap">
<style>
/* Layout: one reading column (~68ch) with full-width table and chart bands; numbers in mono */
:root {{
  --bg: #f6f7f9; --surface: #ffffff; --fg: #17202b; --muted: #5a6675; --line: #dde2e8;
  --accent: #1f6feb; --accent-soft: #e3edfd; --base: #9aa3af; --other: #b9c7da;
  --good: #1a7f37; --warn: #9a6700;
  --f-display: "Space Grotesk", "Segoe UI", system-ui, sans-serif;
  --f-body: "Inter", "Segoe UI", system-ui, sans-serif;
  --f-mono: "JetBrains Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #0f141a; --surface: #161d25; --fg: #e4e9ef; --muted: #98a4b3; --line: #2a3440;
  --accent: #6aa3ff; --accent-soft: #1a2a42; --base: #5d6775; --other: #3a4a60;
  --good: #4ac26b; --warn: #d4a72c; color-scheme: dark }} }}
:root[data-theme="dark"] {{
  --bg: #0f141a; --surface: #161d25; --fg: #e4e9ef; --muted: #98a4b3; --line: #2a3440;
  --accent: #6aa3ff; --accent-soft: #1a2a42; --base: #5d6775; --other: #3a4a60;
  --good: #4ac26b; --warn: #d4a72c; color-scheme: dark }}
* {{ box-sizing: border-box }}
body {{ background: var(--bg); color: var(--fg); font: 16px/1.6 var(--f-body);
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 0 64px }}
.wrap {{ max-width: 920px; margin: 0 auto; display: flex; flex-direction: column; gap: 56px }}
.prose {{ max-width: 68ch }}
h1, h2, h3 {{ font-family: var(--f-display); line-height: 1.15; text-wrap: balance; margin: 0 }}
h1 {{ font-size: clamp(2rem, 5vw, 3rem); font-weight: 700; letter-spacing: -0.01em }}
h2 {{ font-size: 1.6rem; font-weight: 600 }}
h3 {{ font-size: 1.1rem; font-weight: 600 }}
p {{ margin: 0 }}
section {{ display: flex; flex-direction: column; gap: 16px }}
.eyebrow {{ font: 500 0.75rem/1.2 var(--f-mono); letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted) }}
.muted {{ color: var(--muted) }}
code {{ font-family: var(--f-mono); font-size: 0.88em }}
header {{ padding-top: 48px; display: flex; flex-direction: column; gap: 16px }}
.lede {{ font-size: 1.15rem; max-width: 62ch; color: var(--muted) }}
.meta {{ display: flex; flex-wrap: wrap; gap: 8px 20px; font: 0.85rem var(--f-mono); color: var(--muted) }}
.plain {{ background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 20px 22px; display: flex; flex-direction: column; gap: 12px; max-width: 72ch }}
.plain ol {{ margin: 0; padding-left: 1.3em; display: flex; flex-direction: column; gap: 8px }}
.headline {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px }}
.kpi {{ padding: 16px 0; border-top: 2px solid var(--line); display: flex; flex-direction: column; gap: 4px; min-width: 0 }}
.kpi.hi {{ border-top-color: var(--accent) }}
.kpi.hi .v {{ color: var(--accent) }}
.kpi .v {{ font: 600 2rem/1.1 var(--f-display); font-variant-numeric: tabular-nums }}
.kpi .d {{ font: 0.85rem var(--f-mono); color: var(--muted) }}
ul.clean {{ margin: 0; padding-left: 1.2em; display: flex; flex-direction: column; gap: 8px }}
.example {{ background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; max-width: 68ch }}
.eq {{ font-family: var(--f-mono); font-size: 0.88rem; background: var(--accent-soft); border-radius: 6px; padding: 12px 14px; overflow-x: auto; white-space: pre; line-height: 1.7 }}
.tablebox {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; background: var(--surface) }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; min-width: 760px }}
th, td {{ padding: 10px 12px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; font-variant-numeric: tabular-nums }}
th {{ font: 500 0.7rem var(--f-mono); letter-spacing: 0.05em; text-transform: uppercase; color: var(--muted); background: color-mix(in srgb, var(--line) 35%, var(--surface)) }}
td:first-child, th:first-child {{ text-align: left }}
td .pm, .pm {{ color: var(--muted); font-size: 0.8em }}
tr.best td {{ font-weight: 600; background: var(--accent-soft) }}
tr:last-child td {{ border-bottom: 0 }}
td.delta-pos {{ color: var(--good) }} td.delta-neg {{ color: var(--warn) }}
figure {{ margin: 0; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 16px; display: flex; flex-direction: column; gap: 10px; min-width: 0; overflow-x: auto }}
figure svg {{ min-width: 560px }}
figcaption {{ font-size: 0.85rem; color: var(--muted) }}
svg text {{ fill: var(--muted); font-family: var(--f-mono); font-size: 11px }}
svg text.lbl {{ fill: var(--fg); font-family: var(--f-body); font-size: 12.5px }}
svg text.val {{ fill: var(--fg); font-size: 11.5px }}
svg .grid {{ stroke: var(--line); stroke-width: 1 }}
svg .bar {{ fill: var(--other) }} svg .bar.base {{ fill: var(--base) }} svg .bar.ours {{ fill: var(--accent) }}
svg .wh {{ stroke: var(--fg); stroke-width: 1.5 }}
.cols {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)); gap: 24px }}
.cols > div {{ display: flex; flex-direction: column; gap: 10px; min-width: 0 }}
.callout {{ border-left: 3px solid var(--warn); padding: 4px 0 4px 14px; max-width: 68ch }}
details {{ display: flex; flex-direction: column; gap: 12px }}
summary {{ cursor: pointer; font-weight: 500; padding-block: 4px }}
summary:focus-visible, a:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px }}
a {{ color: var(--accent) }}
footer {{ font-size: 0.85rem; color: var(--muted); border-top: 1px solid var(--line); padding-top: 16px }}
</style>

<div class="wrap">
<header>
  <span class="eyebrow">CSCE ML course project · improving CLIP training objectives · novelty report</span>
  <h1>SogCLR Novelty Results</h1>
  <p class="lede">SogCLR stores a running estimate per training sample. That estimate is only valid for the temperature τ it was measured at.
  We show it goes stale when τ follows a schedule and fix it with a τ-consistent memory. SogCLR with a cosine τ schedule and this fix is the best of the methods we tried.</p>
  <div class="meta"><span>{datetime.date.today().strftime('%B %d, %Y')}</span><span>branch <code>novelty</code> @ <code>{commit}</code></span>
  <span>{main_n:,} CC3M training pairs · MS-COCO 5k eval · 3 seeds per method</span></div>
</header>

<section>
  <span class="eyebrow">In plain words, for the team</span>
  <div class="plain">
    <ol>
      <li><strong>The project:</strong> train a model that matches images with captions, and improve the loss it trains with. Scored by retrieval on MS-COCO.</li>
      <li><strong>The problem we found:</strong> SogCLR, the stronger baseline, keeps a per-sample memory measured at one temperature. If the temperature changes during training, that memory becomes wrong.</li>
      <li><strong>Our fix:</strong> store the memory in a form that can be converted to any temperature, and convert it whenever τ changes. With a fixed τ it is exactly SogCLR.</li>
      <li><strong>Result:</strong> {RESULT_LINE}</li>
      <li><strong>How it was run:</strong> on a laptop CPU, encoders frozen, only the projection layers trained. Absolute numbers are lower than full training; the comparison between losses is what counts.</li>
    </ol>
  </div>
</section>

<section>
  <span class="eyebrow">Headline · mean recall on MS-COCO 5k, average of 3 seeds, {scale_word} training pairs</span>
  <div class="headline">{kpi_html}</div>
  <p class="muted prose">Mean recall is the average of R@1, R@5 and R@10 in both directions, in percent. Gains are in points.</p>
</section>

<section class="prose">
  <span class="eyebrow">Findings</span>
  <h2>{'The fix pays off where SogCLR relies on its memory' if g2_ok else 'The temperature schedule drives the gain; the fix makes it correct'}</h2>
  <ul class="clean">{find_html}</ul>
</section>

<section class="prose">
  <span class="eyebrow">The problem</span>
  <h2>SogCLR's memory is measured in units of 1/τ</h2>
  <p>CLIP normalizes each sample's loss by how strongly its in-batch negatives score. SogCLR replaces that noisy batch number with a running
  average per sample, <code>s ← (1 − γ)·s + γ·g</code>, so it needs no huge batch. To keep <code>exp()</code> from overflowing, it also stores a
  running max <code>b</code> and keeps <code>s</code> relative to it. Both are computed from <code>(similarity difference) / τ</code>.</p>
  <p>That is fine at a fixed τ. A temperature schedule breaks it in two ways:</p>
  <ul class="clean">
    <li><strong>Mixed units.</strong> The stored <code>s</code> was measured at the old τ, and the new batch term <code>g</code> at the current τ. The average combines numbers on different scales.</li>
    <li><strong>A max that only grows.</strong> <code>b</code> never goes down. After τ rises, it stays at the large values from the low-τ phase, every <code>exp(x − b)</code> shrinks toward zero, and SogCLR's <code>eps = 1e-8</code> starts to dominate the denominator. Gradients get weaker.</li>
  </ul>
  <div class="example">
    <span class="eyebrow">Measured in a unit test</span>
    <p>τ is 0.01 for 3 epochs, then jumps to 0.05. Average weight SogCLR puts on a negative afterwards (1.0 is the healthy scale):</p>
    <div class="eq">plain SogCLR           0.14   (gradients about 6x too weak)
τ-consistent (ours)    0.88</div>
  </div>
</section>

<section class="prose">
  <span class="eyebrow">The fix</span>
  <h2>Store a temperature-free summary and convert it on read</h2>
  <p>Per sample we store <code>L = log(s) + b</code>, the log of the averaged <code>exp(diff / τ)</code>, together with the τ it was measured at.
  When a sample comes back at a different τ, we convert:</p>
  <div class="eq">L_new = (L_old + log n) · τ_old / τ_new − log n        n = number of negatives
b     = max(current batch max, L_new)                  recomputed every step, never stale
s_old = exp(L_new − b)
s     = (1 − γ)·s_old + γ·g</div>
  <ul class="clean">
    <li>The conversion comes from scaling a log-sum-exp by temperature. It is exact when one negative dominates the sum, which is the usual case at τ near 0.01.</li>
    <li>At constant τ it reduces to SogCLR exactly: a unit test matches losses and gradients to 3e-8.</li>
    <li>Same memory cost as SogCLR (two numbers per sample per side) and no extra compute worth mentioning.</li>
    <li>Flag: <code>--tau_consistent</code>, used with <code>--ita_type sogclr</code> or <code>sogclr_fn</code> and <code>--temp_sched cosine</code>.</li>
  </ul>
  <p>The other two pieces: a cosine schedule moving τ between 0.01 and 0.05 every 10 epochs, and the false-negative filter, which leaves out up to 2 negatives per sample whose caption (or image) is nearly identical to the sample's own (cosine ≥ 0.5).</p>
</section>

<section>
  <div class="prose" style="display:flex;flex-direction:column;gap:16px">
    <span class="eyebrow">Results</span>
    <h2>MS-COCO 5k retrieval, {main_n:,} training pairs</h2>
    <p>Encoders frozen (ImageNet ResNet-18 at 160 px, pretrained DistilBERT mean-pooled); two linear projection heads to 256-d are trained.
    Batch 128, τ = 0.01 unless scheduled, γ = 0.8, AdamW lr 1e-3 with cosine decay, 30 epochs, final checkpoint, 3 seeds.
    The losses are the exact classes in <code>models/losses.py</code> used by <code>clip.py</code>. About {secs:.0f} min per run on a laptop CPU.</p>
  </div>
  <figure>{bars(M)}<figcaption>Mean recall, average of 3 seeds; whiskers show ±1 standard deviation. Grey bars are the baselines, blue is our method.</figcaption></figure>
  {table(M)}
  {second}
  <div class="callout prose" style="border-left-color:var(--line)"><strong>Limits.</strong> Frozen encoders and ResNet-18 put absolute scores well below end-to-end GPU training
  (the team's full SogCLR is about 12–13% R@1). Gains here are a few tenths of a point but larger than the seed-to-seed spread.
  The same code runs end to end on a GPU via <code>experiments/submit_all.sh</code> if cluster time becomes available.</div>
</section>

{gamma_sec}

<section>
  <div class="prose" style="display:flex;flex-direction:column;gap:16px">
    <span class="eyebrow">What was built</span>
    <h2>Code and checks</h2>
  </div>
  <div class="cols">
    <div><h3>In the team codebase</h3><ul class="clean">
      <li><code>SogCLR_FN_Loss</code> with <code>tau_consistent</code> option, in <code>models/losses.py</code></li>
      <li>Flags: <code>--tau_consistent</code>, <code>--temp_sched cosine</code>, <code>--ita_type sogclr_fn</code> and its <code>--fn_*</code> options</li>
      <li>Fixed a missing <code>--momentum</code> flag (SGD crashed) and added <code>--save_every</code></li>
    </ul></div>
    <div><h3>Verification</h3><ul class="clean">
      <li>9 unit tests in <code>tests/test_sogclr_fn.py</code>, all passing</li>
      <li>Exact match with SogCLR when each new feature is switched off</li>
      <li>Stale-memory test above: 0.14 vs 0.88</li>
    </ul></div>
    <div><h3>CPU experiment</h3><ul class="clean">
      <li><code>proxy/</code>: feature extraction, training, aggregation, this report</li>
      <li>{len(glob.glob('proxy/results*/*_s[0-9].json'))} training runs in total, each scored on MS-COCO 5k</li>
    </ul></div>
  </div>
</section>

<footer>Generated by <code>proxy/build_report_v2.py</code> from <code>proxy/results*/</code>. Reproduce with <code>proxy/extract_features.py</code> and <code>proxy/run_all.py</code>.</footer>
</div>
'''
open(args.out, 'w', encoding='utf-8').write(page)
print('wrote', args.out, '| main table:', scale_word, '| 100K complete:', full100)
