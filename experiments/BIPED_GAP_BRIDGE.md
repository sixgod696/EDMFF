# EDMFF weak-edge gap repair: development audit

**Decision: do not deploy.** A one-pass binary repair was inexpensive in algorithmic terms (no learned parameters and no second network pass), but no tested setting earned a held-out run. We do not claim measured latency, improved weights, or a new default. The previously tested CPU fast path is unchanged.

## Experiment

- Existing same-condition BIPEDv2 reconstructions, seeds 41/73/109, not published weights. Use the same removed-identity-shuffle graph and channels-last CPU input for both arms, threshold fixed per seed at 0.59/0.54/0.62 from the earlier development baseline. No weight, score, or default changes.
- BIPEDv2: the existing 20 development images, original plus the same deterministic synthetic darkening. Compare whole-frame tolerance and strict maximum-cardinality one-to-one matching at Chebyshev radius 2 on 10 fixed 256×256 windows. These indicators are not official ODS/OIS/AP.
- Basic repair adds weak pixels 0.04, 0.10 or 0.18 below the threshold across one- or two-pixel gaps, between collinear strong anchors. No iteration. Follow-up adds four-anchor support and rejects lateral evidence, targeting isolated thin one-pixel gaps. All configuration selection was development-only.
- Eligibility: no decrease in tolerant recall/F1/weak-edge recall or strict recall/F1 in either lighting condition; tolerant and strict precision loss no more than 0.25 percentage points; strict unmatched count increase no more than 1%; at least one strict F1 gain. Require one common setting across all seeds. No configuration passed all gates for even one seed. Without a lock, no BIPED official test inference, equal-count holdout control or model-plus-repair timing was run.

| Seed | Mildest basic repair: clean strict F1 Δ (pp) | Dark strict F1 Δ (pp) | Extra unmatched clean / dark |
| --- | ---: | ---: | ---: |
| 41 | −1.870 | −1.728 | 5,964 / 5,289 |
| 73 | −0.942 | −1.824 | 1,937 / 3,431 |
| 109 | −1.058 | −1.639 | 3,598 / 4,836 |

The more selective follow-up greatly reduced additions, but strict F1 changes ranged from −0.0133 to +0.0109 pp across settings/seeds/lighting. None improved the overall tradeoff under the eligibility rules. Unmatched predictions can be duplicates as well as unrelated false edges.

## Why short-gap repair is not a tire solution

Use only the two previously fixed UDED `16-tire` groove windows and the adjacent no-label clutter patch. The tire was not used for fitting or selecting a configuration. The diagnostic fills **all** one- and two-pixel collinear gaps between original strong anchors, irrespective of their confidence. By construction this contains every addition allowed by either variant at the locked baseline thresholds, not longer, curved, or anchor-free repairs.

- Across both groove windows, original and simulated-dark tire, and all three seeds, **zero previously out-of-reach reference pixels became within two pixels of the predictions**, despite a combined 267 added pixels in these windows across the runs. Even this permissive fill did not produce new tolerant reference coverage.
- This is different from connecting fragments that were already detected. For example, in seed 109's second clean window the number of reference pixels near its largest nearby predicted component increased from 69 to 89 under the ceiling, while the count near any predicted edge stayed at 96. That is a geometric upper-bound diagnostic, not a result obtained by a passing candidate. The artificial fill also added one pixel in the fixed clutter patch for seed 41.
- Next research direction: improve weak-edge evidence where the model currently produces no usable anchors, preferably with a training-only change and the same inference graph. Do not select on the tire image. These observations are specific to the tested masks/window, not independent evidence of generalization.

## Reproduce

Use the reconstructed weights from the earlier full-image report, the local BIPEDv2 and UDED data, and PyTorch CPU, NumPy, SciPy and Pillow. No entry point in the historical training code is needed.

```bash
for s in 41 73 109; do
  python -m experiments.eval_gap_bridge dev "$BIPED_EDGES" "$WEIGHTS" experiments/biped_full_metrics.json "gap-${s}.json" --seed "$s"
  python -m experiments.eval_gap_bridge dev "$BIPED_EDGES" "$WEIGHTS" experiments/biped_full_metrics.json "thin-${s}.json" --seed "$s" --thin
done
python -m experiments.lock_gap_bridge gap-41.json gap-73.json gap-109.json basic-lock.json
python -m experiments.lock_gap_bridge thin-41.json thin-73.json thin-109.json thin-lock.json
python -m experiments.audit_gap_ceiling "$UDED" "$WEIGHTS" experiments/biped_full_metrics.json tire-ceiling.json
python -m unittest discover -s experiments -q
```

The audit passed 28 unit tests, including five for gap orientation, boundary handling, nonrecursive additions, lateral rejects and equal-count control. Saved counts: [biped_gap_bridge_metrics.json](biped_gap_bridge_metrics.json).
