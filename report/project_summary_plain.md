# Our Part of the CLIP Project: Plain Summary

## Our goal

The course project: improve how CLIP is trained. Train on 100K image-caption pairs from CC3M, then test on
MS-COCO by checking whether the model finds the right caption for each image and the right image for each
caption.

Our part: find a **new change to the training objective** that beats the baselines (CLIP and SogCLR), for the
+10 novelty points.

## Background in one paragraph

CLIP learns by pulling each image toward its own caption and pushing it away from the other captions in the
batch (the "negatives"). That needs big batches. SogCLR fixes this for small batches by keeping a **memory for
each training sample**: a running average of how hard its negatives are. One knob, **γ**, sets how fast that
memory updates. The course default is γ = 0.8, which mostly trusts the newest batch. A second knob, the
**temperature τ**, sets how sharply the model focuses on the hardest negatives.

## Our procedure

1. **Built a cheap laptop version.** We had no GPU, so we froze pretrained encoders and trained only small
   layers on top. Each run took minutes, so we could test many ideas with 3 seeds each.
2. **Screened ideas.** A false-negative filter barely helped. A **cosine temperature schedule** (τ cycling
   between 0.01 and 0.05) clearly helped.
3. **Found a flaw.** SogCLR's memory is stored in units that depend on τ. When the schedule changes τ, the
   stored memory goes stale. We built a fix ("τ-consistent memory") and unit-tested it.
4. **Swept γ.** Lower γ (more reliance on memory) made our fix matter more. γ = 0.2 was best.
5. **Checked the alternatives.** Learned temperatures (iSogCLR-style) and partial fine-tuning: neither changed
   the conclusion.
6. **Ran the real thing on HPRC.** Full end-to-end training on A100 GPUs, 3 seeds per setting, 30 runs in total.
7. **Tested our explanation** with a memory-reset experiment.

## Results (full GPU training, mean recall)

| Method | Score |
|---|---|
| CLIP | 26.35 |
| SogCLR (course default) | 28.06 |
| SogCLR, schedule only | 28.00 |
| SogCLR, γ = 0.2 only | 27.45 |
| **SogCLR + schedule + γ = 0.2 (ours)** | **29.11** |
| Same + our τ-consistent fix | 28.47 |

## Why our method is better

- **It wins clearly.** +2.76 over CLIP and +1.05 over SogCLR. Even the worst seed of ours beats the best seed of
  every other setting, so it isn't luck.
- **Neither change works alone, only the pair does.** That's the novel part: nobody would find this by tuning
  one knob at a time.
  - **Low γ alone hurts.** The memory then averages over many old snapshots of a model that keeps changing, so
    it carries outdated information.
  - **The schedule alone does nothing** at γ = 0.8. The memory barely matters at that setting, so SogCLR acts
    almost like plain CLIP.
  - **Together they win.** Low γ gives a smooth, stable estimate, and something about how SogCLR's memory
    reacts to each change in τ keeps it from going too stale.
- **It's free.** No extra memory, no extra compute, just two settings changed.

## The honest part

- **Our τ-consistent fix is not what makes it better.** It helps with frozen encoders but hurts in full
  training. That told us plain SogCLR's "wrong" handling of τ changes is actually useful.
- **We tested whether it's simply a memory reset.** It's only partly that: a reset recovers about a fifth of
  the gain.
- **So:** we show *that* the schedule and low γ work together, and we've narrowed down *why*, but the exact
  mechanism is still open. That's listed as a limitation in the report.

## Where to find more

- Full report page: https://claude.ai/artifact/Ho5nTQaaT55FcXXsfqcnvd
- Written section for the final paper: `report/our_part_final_report.md`
- Raw results: `code/experiments/results_hprc/` (GPU) and `code/proxy/results*/` (laptop)
