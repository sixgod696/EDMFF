# EDMFF frozen-feature output calibration

## Protocol

Motivation: preceding same-graph local grayscale training raised average low-contrast recall but also caused false edges and seed-specific ordinary-image regressions. Instead of modifying all weights, freeze the reconstructed baseline feature extractor and all but eight output tensors. Optimize only three existing final transposed-convolution weights and biases and two existing active partial-convolution tensors in fusion: **45 of 75,568 parameters (0.0595%)**. This changes neither registered parameter count, graph, input preprocessing, nor inference operators. The large unused fusion depthwise tensors are frozen as well. Side-supervision and final loss are the same as before, not a new architecture.

Use the same starting checkpoints, 500 continuation steps, crop and augmentation sequence, training/validation membership, AdamW LR and seed as the [previous local grayscale experiment](BIPED_LOCALGRAY.md). A matched restricted-head control receives grayscale without compression, while restricted-head treatment receives the identical augmented batches used by the previous full-network treatment. The only difference with the preceding full update is which parameters are trainable. Check all frozen tensors are **exactly equal** to the originals after training.

Reuse the same development baseline metrics, with verification of exact dev identity and baseline thresholds. All three conditions (clean, simulated dark, low-local-contrast grayscale) and strict/tolerant gates from the [earlier protocol](LOCALGRAY_PROTOCOL.md) continue to apply. Selection uses only the 20 development images. Preserve all earlier adoption criteria; run locked-candidate test/tire and isolated timing only on dev-qualified variants. No default/paper/main changes.

Separately, to diagnose whether information is already present in lateral heads, use the original reconstructed checkpoints only on 10 fixed development images (every second image from the same 20). For each input, rank each side-logit's sigmoid scores by confidence and take exactly as many foreground pixels as the fused mask at its original baseline threshold. Ties use fixed row-major order. Aggregate full-frame tolerance counts and strict center-window matching; a whole-frame budget does not guarantee equal cropped counts. A diagnosis about relative per-side ranking, not a runnable replacement selected by test. No tire or test images are used for this side diagnostic.

## Side-balance follow-up (development-selected hypothesis)

The side-budget audit identified complementary behavior: the shallow head had greater weak-gradient recall under fixed whole-image predicted-pixel counts, whereas the middle head ranked better on strict F1. Therefore inspect five small, fixed scale triples (fine 1.15, mid 1.15, coarse 0.8, combined, uniform-control 1.15). Alter only pre-fusion side logits. These scales are adapted to the development finding, not an independent replication. Candidate threshold grid is restricted to baseline threshold ±0.01, plus the original threshold. Direct scaling folds into the final transposed-convolution weights and biases for each side; validate the folded graph, including odd dimensions, and if a dev candidate qualifies validate its threshold mask in a full-image example before test. All previous three-condition gates remain. No extra runtime layer is required.

## Restricted head training results

All six checkpoints kept the 36 frozen tensors exactly unchanged, and all eight trainable tensors changed. Three-seed average strict center-window F1 at the original locked threshold:

| Model | Clean | Simulated dark | Low local contrast |
| --- | ---: | ---: | ---: |
| Starting reconstruction | 43.71% | 44.42% | 39.11% |
| 45-parameter grayscale control | 43.95% | 44.36% | 39.35% |
| 45-parameter local-contrast treatment | 43.76% | 44.15% | 39.20% |

Low contrast precision 39.21%→38.59%, recall 51.51%→51.33% for treatment. Neither arm even passed all three tolerant development guards at any threshold for any seed. The restricted projection update alone does not reproduce the benefit from full network training plus weight interpolation.

## Side-budget diagnosis

Whole-image predicted-pixel count is exactly matched per image. Across the fixed ten development images, the mean tolerant weak-gradient recall was **higher for the shallow lateral head**; its strict F1 is worse, so swapping it in would sacrifice precision.

| Original checkpoint output | Strict F1 (clean / dark / low contrast) | Low-contrast tolerant F1 | Low-contrast tolerant faint recall |
| --- | --- | ---: | ---: |
| Shallow side | 39.51 / 39.90 / 34.39% | 44.47% | 48.82% |
| Middle side | 43.69 / 45.07 / 40.05% | 56.60% | 38.20% |
| Coarse side | 26.35 / 27.45 / 26.26% | 46.59% | 32.33% |
| Fused | 43.71 / 44.42 / 39.11% | 60.11% | 36.50% |

The values reflect different distribution of predictions at equal full-frame count, not equal strict predicted count inside the center windows. The shallow side has more faint-label coverage but considerable clutter; middle-side scores have better strict ranking; coarse side is weakest in this budget comparison. There is recoverable weak-edge evidence before fusion in these development images; that does not establish recoverability of the original tire grooves.

## Folded scaling results

Mean strict F1 on the same three development conditions, at the original locked per-seed thresholds (0.59 / 0.54 / 0.62):

| Side multipliers | Clean | Simulated dark | Low local contrast |
| --- | ---: | ---: | ---: |
| All 1 (baseline) | 43.71% | 44.42% | 39.11% |
| Fine 1.15 | 43.30% | 43.68% | 38.99% |
| Middle 1.15 | 44.11% | 44.71% | 39.59% |
| Coarse 0.8 | **44.59%** | **44.93%** | 40.27% |
| Fine 1.15, middle 1.15, coarse 0.8 | 44.51% | 44.63% | **40.44%** |
| Uniform 1.15 | 43.20% | 43.73% | 38.80% |

At coarse 0.8, seeds 41 and 109 strictly improved F1 across all three conditions and had fewer unmatched predictions in each condition. However seed 73 gains low-contrast strict F1 by 0.72 pp but loses clean F1 by 0.25 pp and dark F1 by 1.34 pp, with +2,073 and +3,601 unmatched predictions. No fixed scale triple and original threshold ±0.01 passed all three development guards for any seed. **No new weights or default promoted; no new BIPED held-out, real tire, or latency evaluation.**

The most useful next hypothesis is selective fusion reliability rather than globally increasing the shallow response: amplify fine evidence only when reliable and avoid coarse-side clutter. Static scaling can be folded into existing parameters without a new runtime operation, but the measured average improvement is not enough to guarantee cross-seed safety. All work this round performed on cloud CPU. Repeated use of this development split makes these exploratory results, not independent validation.

## Reproduce

```bash
for s in 41 73 109; do
  python -m experiments.train_light_head "$BIPED_EDGES" "$START" "$WEIGHTS" --seed "$s"
  python -m experiments.eval_local_contrast dev "$BIPED_EDGES" "$START" "$WEIGHTS" experiments/biped_full_metrics.json "head-$s.json" --seed "$s" --candidates headctrl headlocal --reuse-baseline "dev-$s.json"
  python -m experiments.scale_fusion_audit "$BIPED_EDGES" "$START" experiments/biped_full_metrics.json "$FOLDED_WEIGHTS" "scale-$s.json" --seed "$s"
done
python -m experiments.audit_side_budget "$BIPED_EDGES" "$START" experiments/biped_full_metrics.json side-budget.json
python -m unittest discover -s experiments -q
```

The baseline dev JSON files in the second command come from the preceding local-gray experiment. All 34 unit tests passed, including frozen-gradient scope and equivalence of explicit scale vs folded checkpoint on even and odd image sizes. The folded check is numeric synthetic parity, not actual CPU timing. Full metrics in [biped_lighthead_metrics.json](biped_lighthead_metrics.json).
