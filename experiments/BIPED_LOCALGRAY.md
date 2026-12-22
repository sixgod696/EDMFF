# EDMFF locally compressed grayscale training

## Motivation

The preceding gap-fill audit found that reconnecting existing strong anchors cannot recover completely missed tire grooves. This experiment changes the training signal instead. See [protocol](LOCALGRAY_PROTOCOL.md) for the predeclared evaluation and subsequent development-only corrective experiment.

No new inference operators, second model pass or extra parameters. All six trained checkpoints load into the same 75,568-parameter reconstructed EDMFF graph. Both training arms began with the same seed-specific baseline and took 500 paired updates (AdamW LR 0.00015; batch 6; crop 112). In each batch two crops become grayscale; treatment additionally attenuates local contrast against a low-pass background. Four original or darkened RGB crops anchor ordinary supervision. Matched control sees the same labels, crops, flips, gray conversion and sensor noise without local compression.

A fixed training-only audit of 48 crops from 12 images (20,692 labels) found median local center-to-flank contrast of 18→11 gray levels. The share in the fixed 4–20 level range was 53.84%→72.09%; below 4 levels increased from 1.87%→5.82%. This verifies the intended intervention but also shows that some weak labels can become hard to observe. No guarantee that every label stays visible.

## First comparison

Three-seed mean strict one-to-one center-window results on the **20 development images**, using the original locked baseline threshold per seed (0.59/0.54/0.62). All in percent; not paper ODS/OIS/AP. The same baseline reconstruction, not the original published checkpoint, was used for all comparisons.

| Condition / metric | Original reconstructed | Matched grayscale control | Local compression |
| --- | ---: | ---: | ---: |
| Clean F1 | 43.71 | 40.58 | 40.13 |
| Simulated dark F1 | 44.42 | 40.87 | 40.78 |
| Synthetic low-local-contrast F1 | 39.11 | 41.82 | 42.89 |
| Low contrast recall | 51.51 | 56.79 | 66.89 |
| Low contrast weak-gradient recall | 36.64 | 35.97 | 49.19 |
| Low contrast precision | 39.21 | 33.32 | 31.70 |

The treatment increases low-contrast strict recall versus even the grayscale control by 10.09 percentage points (unrounded: 10.095), and its strict low-contrast F1 by 1.07 points. This is a development-only sensitivity/precision tradeoff. Neither arm passed all development conditions with any single threshold. Do not infer real tire recovery, generalization or quality improvement across the board.

## Corrective weight interpolation (+25% of the observed update)

The full training update degraded normal precision; an additional fixed interpolation was evaluated on the same development set, without new training. The same 25% factor was used for both arms and all seeds. No additional inference cost is required by the graph, but no actual timing was run because no candidate qualified.

| Condition / metric | Original reconstructed | Grayscale control +25% update | Local compression +25% update |
| --- | ---: | ---: | ---: |
| Clean F1 | 43.71 | 44.73 | 44.67 |
| Simulated dark F1 | 44.42 | 45.21 | 45.00 |
| Synthetic low-local-contrast F1 | 39.11 | 41.58 | 41.96 |
| Low contrast precision | 39.21 | 40.46 | 39.93 |
| Low contrast recall | 51.51 | 54.40 | 55.89 |
| Low contrast weak-gradient recall | 36.64 | 37.79 | 39.40 |

Across all three conditions the average strict F1 improves relative to the reconstructed baseline at its original threshold. However the control also improves, and the locally compressed treatment's per-seed results are not consistently better. At the original threshold, seed 41 clean F1 changes −0.38 pp, low contrast −0.27 pp, with 3,152 and 2,491 more unmatched predictions. Seed 73 low contrast gains 6.90 pp, but adds 1,089 unmatched predictions. At tuned threshold 0.53, seed 73 passes the tolerant development screen but has more strict unmatched predictions in clean and low contrast (+4,397 and +1,685).

| Seed | Full grayscale ctrl: tolerant feasible / strict feasible | Full treatment | Interpolated ctrl | Interpolated treatment |
| --- | ---: | ---: | ---: | ---: |
| 41 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 73 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 |
| 109 | 9 / 0 | 7 / 0 | 4 / 0 | 5 / 0 |

**Decision:** preserve the previous speed path and original default. None of the four alternatives passed the strict three-condition development gates for any seed, so no BIPED official test or UDED tire evaluation, no new latency/throughput claims, and no model promoted. Interpolation gives useful evidence that mixing a small training update into the starting model can improve average strict metrics, but the effect is seed-dependent and the test set remains untouched this round.

## Reproduction

Run from the repository root with local BIPEDv2 data and reconstructed weights from the earlier full-image report:

```bash
for s in 41 73 109; do
  python -m experiments.train_local_contrast "$BIPED_EDGES" "$START" "$WEIGHTS" --seed "$s"
  python -m experiments.eval_local_contrast dev "$BIPED_EDGES" "$START" "$WEIGHTS" experiments/biped_full_metrics.json "dev-$s.json" --seed "$s"
done
python -m experiments.audit_local_contrast "$BIPED_EDGES" audit.json
python -m experiments.interpolate_local_contrast "$START" "$WEIGHTS" "$WEIGHTS"
for s in 41 73 109; do
  python -m experiments.eval_local_contrast dev "$BIPED_EDGES" "$START" "$WEIGHTS" experiments/biped_full_metrics.json "blend-$s.json" --seed "$s" --candidates grayctrl25 localgray25 --reuse-baseline "dev-$s.json"
done
python -m unittest discover -s experiments -q
```

All 32 unit tests passed. The full aggregate counts, development grids, and fixed-training contrast audit are in [biped_localgray_metrics.json](biped_localgray_metrics.json). All training and evaluation performed on cloud CPU; no local machine or finalized paper changes.
