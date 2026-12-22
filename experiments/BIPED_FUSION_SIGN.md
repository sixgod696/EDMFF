# Signed coarse-vote diagnostic

A coarse side multiplier of 0.8 improved strict development F1 in two reconstructed seeds but increased unmatched predictions in the third. This follow-up is an explanatory audit, not a new optimized checkpoint.

The deployed Fusion's partial convolutions affect only the shallow channel. The middle and coarse channel contributions to the pre-Smish sum are pointwise `tanh(z)+tanh(tanh(z))`. Downscaling the coarse logit attenuates *positive and negative* signed contributions. In the relevant probability range above 0.5, attenuation of a negative coarse vote can thus ADD a predicted edge, not remove it.

On the same 20 development images as the earlier report, generate all three original side maps once per input, replay the baseline and 0.8 coarse scale, and keep each original threshold (0.59, 0.54, 0.62). Bucket prediction changes by coarse-logit sign and by whether the location is within Chebyshev radius 2 of any reference pixel. Proximity does not distinguish duplicates or prove correctness. Separately repeat strict cardinality matching in the same 10 fixed center windows. Strict counts reconcile exactly with the earlier [fusion-balance results](BIPED_LIGHTHEAD.md). Simulated dark and locally compressed grayscale follow the same deterministic protocols; no real night or tire predictions in this round.

## Why seed 73 worsens

| Seed/condition | Predicted points added | Of added: outside 2px label proximity | Predicted points removed | Δ strict unmatched |
| --- | ---: | ---: | ---: | ---: |
| 41 clean | 534 | 319 | 5,929 | −5,273 |
| 41 dark | 336 | 201 | 5,242 | −4,606 |
| 41 low contrast | 457 | 229 | 4,827 | −4,322 |
| 73 clean | 2,689 | 1,031 | 0 | +2,073 |
| 73 dark | 4,148 | 1,898 | 0 | +3,601 |
| 73 low contrast | 1,113 | 252 | 0 | +761 |
| 109 clean | 751 | 406 | 4,456 | −3,569 |
| 109 dark | 691 | 404 | 5,455 | −4,468 |
| 109 low contrast | 372 | 98 | 2,885 | −2,351 |

These are center-window counts, not the full-frame totals that are also saved in the JSON. **Every added point was at a negative coarse logit, and every removed point at a positive coarse logit.** In seed 73 the 0.8 multiplier never removed a predicted point in these windows, while allowing 2,689 clean and 4,148 dark points to cross the threshold. Strict unmatched rises even though some new labels gain nearby coverage (520 clean, 496 dark). Under the same perturbation seed 41 and 109 remove many more predictions than they add. This explains the sign mechanism behind the different observed mask changes; it does not prove all negative coarse votes are valid vetoes or which are responsible for a semantic error.

## Which faint annotations had pre-fusion evidence?

In the same ten fixed center windows, match the original fused prediction count **within each window** for each lateral head by selecting its highest raw logits (row-major ties). Count per-reference faint-label coverage within radius 2, not just a marginal recall difference. Raw-logit ranking avoids extra discretization ties. This selection uses a baseline-derived prediction count solely for diagnosis; it is not a deployable threshold.

Synthetic low-local-contrast condition, 13,291 faint labels per seed:

| Seed | Shallow covers, fused misses | Subset also covered by middle | Fused covers, shallow misses |
| --- | ---: | ---: | ---: |
| 41 | 2,717 | 1,425 | 585 |
| 73 | 1,355 | 2 | 275 |
| 109 | 4,208 | 824 | 1,799 |
| Total across seeds | 8,280 | 2,251 | 2,659 |

There is weak-edge coverage before fusion at equal center-window predicted count; final fusion loses some and gains others. Simple two-head agreement alone would recover only a subset (especially poor for seed 73). These are tolerant per-label coverage sets, not one-to-one matched labels or evidence of complete physical grooves.

## Decision

Do not globally attenuate signed coarse logits as though coarse votes were purely positive. Explore training-only preservation of reliable coarse background vetoes and recovery of genuine shallow weak evidence, allowing the model to learn from labels rather than trusting agreement alone. Keep the same inference graph where possible, and evaluate any new runtime gate separately for actual latency.

No new test or tire selection, no weight update or latency claim. All 37 unit tests passed, including sign mechanism, bucket counts and paired-coverage sanity checks. Exact figures in [biped_fusion_sign_metrics.json](biped_fusion_sign_metrics.json).

```bash
python -m experiments.audit_fusion_sign "$BIPED_EDGES" "$START" experiments/biped_full_metrics.json sign-audit.json
python -m unittest discover -s experiments -q
```
