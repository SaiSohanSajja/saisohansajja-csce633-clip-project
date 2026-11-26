# Temperature Schedules and SogCLR's Memory: What Actually Improves CLIP Training

*Our part of the CSCE 689 project (Sohan). All numbers are mean recall on MS-COCO 5k retrieval (average of
image→text and text→image R@1/5/10), reported as mean ± std over 3 seeds unless marked otherwise.*

## 1. Summary

- **Best method: SogCLR + cosine temperature schedule + memory rate γ = 0.2.** Trained end to end on
  the 100K CC3M subset (ResNet-50 + DistilBERT, 30 epochs, HPRC A100), it reaches **29.11 ± 0.20**, against
  **28.06 ± 0.28** for SogCLR and **26.35 ± 0.12** for CLIP (+1.05 and +2.76). The lowest seed of our method
  (28.89) beats the highest seed of every other configuration we ran.
- **The gain comes from combining the two.** Each part on its own does nothing or hurts: γ = 0.2 alone gives
  27.45 (−0.61 vs SogCLR), and the schedule alone at the default γ = 0.8 gives 28.00 (−0.06).
- **Why they interact.** SogCLR's per-sample memory is stored in units of 1/τ. When τ rises, the stored values
  go stale and the old memory is effectively wiped out (we show this numerically). We designed a fix,
  *τ-consistent memory*, which keeps the memory valid across τ changes. It helps when the encoders are frozen
  (up to +0.45, growing as γ falls), but **hurts end to end** (28.47 vs 29.11). So the "bug" is useful once
  the encoder trains.
- **A plain memory reset explains only part of it.** Resetting SogCLR's memory every 10 epochs at constant τ
  gives +0.31 (27.76 vs 27.45, every seed higher), but that's far short of the schedule's gain. Adding the reset
  to τ-consistent memory makes it worse (27.50). The benefit depends on how the stale memory interacts with
  the changing τ, not just on throwing memory away. The exact mechanism is still open (Section 8).
- **Negative results** (Section 7): a false-negative filter and learned per-sample temperatures (iSogCLR-style)
  did not help.

## 2. Background

SogCLR (Yuan et al., ICML 2022) makes CLIP's contrastive loss work at small batch sizes by replacing the
in-batch normalizer with a per-sample moving average. For an image anchor *i* with similarity differences
`d_ij = <x_i, t_j> − <x_i, t_i>` over in-batch negatives *j*:

    g_i = mean_j exp(d_ij / τ)            batch estimate
    s_i ← (1 − γ) s_i + γ g_i             memory, one scalar per training sample
    weight on negative j  ∝  exp(d_ij / τ) / s_i

γ sets how fast the memory moves: γ = 1 is plain in-batch normalization, and small γ averages over many
past visits. The course default is γ = 0.8. For numerical safety the implementation stores `s_i` relative to a
running maximum `b_i = max(d_ij / τ)` that never decreases.

Temperature schedules (Kukleva et al., ICLR 2023) vary τ during training. A cosine schedule moves τ between
τ_min and τ_max, alternating between phases that focus on hard negatives and phases that learn broader
structure:

    τ(t) = τ_min + ½ (τ_max − τ_min) (1 + cos(2π t / T)),   τ_min = 0.01, τ_max = 0.05, T = 10 epochs

## 3. The interaction: SogCLR's memory under a changing τ

Both `s_i` and `b_i` are measured in units of 1/τ. When τ changes, two things happen:

1. **Mixed units.** The memory measured at the old τ is averaged with a batch estimate at the new τ.
2. **Stale maximum.** After τ rises, `b_i` still holds the large values from the low-τ phase. Every
   `exp(d/τ − b)` becomes tiny, so the old memory term underflows and `s_i` collapses to roughly `γ g_i`.
   The memory is effectively erased, and negatives get less weight until it rebuilds.

A unit test with τ = 0.01 for three epochs and then 0.05 shows the average weight on a negative falling to
**0.14** (healthy ≈ 1).

## 4. Our proposed fix: τ-consistent memory

We store a temperature-free summary of the memory with the τ it was measured at, and convert it on read:

    L_i = log(s_i) + b_i = log mean_j exp(d_ij / τ_i^mem)
    L_i' = (L_i + log n) · τ_i^mem / τ − log n           (n = number of negatives)
    b_i = max(max_j d_ij / τ, L_i'),   s_i = (1 − γ) exp(L_i' − b_i) + γ g_i

The conversion follows from `LSE(z/τ') ≈ (τ/τ') LSE(z/τ)`, which is exact when one negative dominates. At constant
τ it is algebraically identical to SogCLR (unit test: losses and gradients match to 3e-8). In the τ-jump test the
mean negative weight stays at **0.88** instead of 0.14. It costs no extra memory (`--tau_consistent`).

## 5. Setup

| | Laptop proxy (Sections 6.1–6.2) | Partial fine-tuning (6.3) | Full training on HPRC (6.4) |
|---|---|---|---|
| Image encoder | ResNet-18, frozen (160 px) | ResNet-18, last block trained | ResNet-50, fully trained |
| Text encoder | DistilBERT, frozen (mean-pooled) | frozen | DistilBERT, fully trained |
| Training data | 100K CC3M (also 25K) | 50K CC3M | 100K CC3M |
| Epochs / batch | 30 / 128 | 10 / 128 | 30 / 128 |
| Optimizer | AdamW lr 1e-3 (heads) | AdamW 1e-3 heads, 1e-4 block | AdamW lr 2e-4, cosine, 5 warmup |
| Seeds | 3 | 3 | 3 (42, 1, 2) |

All three use the same loss classes from `bimodal_exps/models/losses.py`. Evaluation is the course protocol
(MS-COCO 5k images, 25K captions). Frozen BatchNorm in partial fine-tuning. The base τ is 0.01 throughout.

## 6. Results

### 6.1 Laptop proxy, frozen encoders, 100K CC3M

| Method | Mean recall |
|---|---|
| CLIP | 10.94 ± 0.15 |
| SogCLR (γ = 0.8) | 12.68 ± 0.07 |
| SogCLR + false-negative filter | 12.81 ± 0.04 |
| SogCLR + cosine τ | 13.37 ± 0.09 |
| SogCLR + cosine τ + τ-consistent | 13.44 ± 0.07 |

The same ordering holds on the 25K subset (CLIP 7.54, SogCLR 8.93, + cosine τ 9.36, + τ-consistent 9.44).

### 6.2 Laptop proxy: γ sweep with cosine τ

| γ | SogCLR + cosine τ | + τ-consistent | Gain from fix |
|---|---|---|---|
| 0.8 | 13.37 ± 0.09 | 13.44 ± 0.07 | +0.07 |
| 0.5 | 13.33 ± 0.11 | 13.54 ± 0.10 | +0.21 |
| 0.2 | 13.21 ± 0.09 | **13.58 ± 0.13** | +0.37 |
| 0.1 | 12.96 ± 0.13 | 13.41 ± 0.17 | +0.45 |

With frozen encoders the fix helps more the more SogCLR relies on memory, which matches the staleness
explanation. γ = 0.2 without the schedule gives 12.56 ± 0.20.

### 6.3 Partial fine-tuning (laptop, ResNet-18 last block trained, γ = 0.2, cosine τ with T = 3.33 epochs)

| | Epoch 5 (halfway) | Epoch 10 (final) |
|---|---|---|
| SogCLR + cosine τ | 10.27 ± 0.20 | 12.01 ± 0.12 |
| + τ-consistent | **10.84 ± 0.14** | 12.01 ± 0.09 |

Once the encoder trains, the fix only speeds up early training (+0.57 at the halfway point, on every seed).
The final scores tie.

### 6.4 Full end-to-end training on HPRC (ResNet-50 + DistilBERT)

| Method | γ | Schedule | i2t R@1 | t2i R@1 | Mean recall |
|---|---|---|---|---|---|
| CLIP | — | — | 12.52 | 9.28 | 26.35 ± 0.12 |
| SogCLR | 0.8 | — | 13.52 | 10.41 | 28.06 ± 0.28 |
| SogCLR | 0.2 | — | 13.43 | 9.91 | 27.45 ± 0.25 |
| SogCLR | 0.8 | cosine | 13.64 | 10.47 | 28.00 ± 0.09 |
| SogCLR + τ-consistent | 0.8 | cosine | 13.37 | 10.49 | 27.71 ± 0.38 |
| **SogCLR** | **0.2** | **cosine** | **14.27** | **11.01** | **29.11 ± 0.20** |
| SogCLR + τ-consistent | 0.2 | cosine | 13.87 | 10.69 | 28.47 ± 0.20 |

γ sweep with the cosine schedule (seed 42 only for γ = 0.5 and 0.1):

| γ | 0.8 | 0.5 | 0.2 | 0.1 |
|---|---|---|---|---|
| Mean recall | 28.00 | 28.67 | **29.11** | 28.34 |

**Memory-reset test** (`--mem_refresh K`: each sample's memory is reset once every K epochs; constant τ unless noted):

| Method | Mean recall |
|---|---|
| SogCLR γ = 0.2, no reset (from above) | 27.45 ± 0.25 |
| SogCLR γ = 0.2, reset every 10 epochs | 27.76 ± 0.05 |
| SogCLR γ = 0.2, reset every 5 epochs (1 seed) | 27.09 |
| SogCLR γ = 0.2 + cosine τ + τ-consistent, no reset (from above) | 28.47 ± 0.20 |
| SogCLR γ = 0.2 + cosine τ + τ-consistent, reset every 10 epochs | 27.50 ± 0.42 |

An occasional reset helps a little at constant τ (+0.31, all three seeds above the best no-reset seed), but
resetting more often hurts. Neither recovers the 29.11 of the schedule, and adding resets to τ-consistent
memory lowers its score.

## 7. Negative results

- **False-negative filter** (SogCLR-FN: drop up to 2 negatives per anchor whose caption or image is a
  near-duplicate of the positive). +0.13 over SogCLR with frozen encoders, nothing on top of the schedule. It
  flags under 1% of negatives at the thresholds we tried.
- **Learned temperatures.** Per-sample learned τ (iSogCLR-style, Qiu et al., ICML 2023) and a single shared
  learned τ, with and without τ-consistent memory. τ collapses to its lower bound (0.005) within a few epochs.
  All variants score below plain SogCLR (11.5 to 12.7 vs 12.68, single seed).
- **τ-consistent memory end to end.** See Section 6.4. It is correct and helps with frozen encoders, but does
  not improve final accuracy when the encoders train.

## 8. Discussion

1. **The schedule needs low γ, and low γ needs the schedule.** With a constant τ, low γ means the memory
   averages over many visits from earlier versions of the encoder, so it hurts (27.45). The schedule turns
   the same low γ into the best setting (29.11). The γ sweep peaks at 0.2.
2. **Our fix helps in one regime and hurts in the other.** With frozen encoders the embeddings do not drift,
   so old memory stays accurate, and keeping it valid across τ changes helps. With trained encoders it hurts.
   So plain SogCLR's "inconsistent" handling of τ changes is doing something useful when encoders train.
3. **It is not simply a memory reset.** Our first explanation was that each τ rise wipes outdated memory. A
   timed reset tests this. It helps a little at constant τ (+0.31), which supports the idea that outdated
   memory hurts, but it recovers only about a fifth of the gap to 29.11, and it hurts τ-consistent memory.
   What plain SogCLR does after τ rises is a gradual one: the stale running maximum shrinks both the old
   memory and the new batch estimate, so for a while the `eps` term dominates and gradients are scaled down,
   until the maximum catches up. This acts more like an automatic, per-sample down-weighting during the
   high-τ phase than a reset. Checking this (for example, by logging the effective weight scale over a period)
   is the natural next step.
3. **Practical recipe.** For SogCLR with small batches: use a cosine τ schedule (0.01 to 0.05, period 10 epochs)
   and set γ = 0.2. It costs nothing extra.

## 9. Limitations

- One architecture and one dataset size (100K CC3M). The γ = 0.5 and 0.1 runs are single seed.
- We show that plain SogCLR's handling of τ changes matters (the τ-consistent and reset ablations), but we
  have not pinned down the exact mechanism.
- The laptop proxies use frozen or partly frozen encoders and smaller models, so their absolute scores are far
  below end-to-end training. We use them only for comparisons within each setup.

## 10. Reproducing

- Full training: `bash experiments/submit_all.sh` on HPRC (see `experiments/README.md`). Main flags:
  `--ita_type sogclr --sogclr_gamma 0.2 --temp_sched cosine --temp_min 0.01 --temp_max 0.05 --temp_period 10`,
  plus `--tau_consistent` or `--mem_refresh K` for the ablations. Raw results: `experiments/results_hprc/`.
- Laptop proxy: `proxy/extract_features.py`, `proxy/train_heads.py`, `proxy/train_finetune.py`. Results in
  `proxy/results*/`.
- Unit tests: `python tests/test_sogclr_fn.py`.

## References (verify before submitting)

- Yuan et al. *Provable Stochastic Optimization for Global Contrastive Learning: Small Batch Does Not Harm
  Performance.* ICML 2022.
- Qiu et al. *Not All Semantics are Created Equal: Contrastive Self-supervised Learning with Automatic
  Temperature Individualization.* ICML 2023.
- Kukleva et al. *Temperature Schedules for Self-Supervised Contrastive Methods on Long-Tail Data.* ICLR 2023.
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021.
