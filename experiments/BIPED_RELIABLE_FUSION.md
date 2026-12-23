# Spatially adaptive reliable fusion — EDMFF research candidate

## Design

The signed vote audit demonstrated why manually downweighting coarse logits can remove useful positive votes and also lift negative vetoes. The former hurts recall, the latter adds false predictions. This experiment learns **input-dependent, per-pixel weights** over the *signed* intermediate fusion contributions, not over absolute confidence or grayscale previews.

With `v = attn + attn2 = [s,m,c]` (shallow, middle, coarse votes), use a zero-initialized 1×1 convolution to compute two bounded deltas:

```
(d1,d2) = 0.25 * tanh(W @ v + b)
weights = (1+d1, 1+d2, 1-d1-d2)
logit = Smish(sum(v) + d1*(s-c) + d2*(m-c))
```

The weights are positive, sum to 3 and preserve the original identity at initialization. They are feature-dependent learned coefficients, not calibrated per-feature probabilities. A matched static arm uses the same two-delta formula with two learned constants instead of a 3→2 convolution. Dynamic adds eight parameters (75,576 total); static adds two (75,570). This is not a claim of no overhead, since real per-pixel gating adds operations.

Freeze all original tensors; verify they are bitwise identical to the starting reconstructed checkpoint at completion. Both arms receive the exact same 500 updates, crop stream and synthetic grayscale/contrast augmentation used by the prior local-contrast experiment (180 train images, batch 6 of 112×112, 2 locally compressed grayscale crops and 4 ordinary/dark RGB). The baseline features are evaluated once per training batch; only small gate parameters are optimized (AdamW LR .003). Standard final BCE/Dice plus a .20 threshold-aware anchor term and .05 baseline logit preservation penalty. Anchors use exact label positives with local gray range ≤20 and baseline logit below threshold+0.15; negatives must be outside a radius-2 reference band and above threshold−0.15. Anchor counts are recorded separately; both arms use the same masks and supervision. No test/tire fitting.

Gate selection uses exactly the existing 20 BIPEDv2 dev images and three conditions, with single-threshold precision, recall, strict F1, faint recall and unmatched guards as in [prior protocol](LOCALGRAY_PROTOCOL.md). The three baseline seeds are reconstructed, not published weights. The official BIPED test and the fixed tire windows are only used for dev-qualified candidates; no re-selection on either. Independently benchmark actual forward+sigmoid on the same four preselected dev inputs per seed, channels-last cloud CPU, two threads, warmup plus 24 alternating samples per arm. This timing is not disk I/O, GPU throughput, or a paper speed result. The existing 3% median and 5% P90 guard applies to replacement decisions, not to reporting hypotheses.

## First matched gate result

At the existing locked per-seed thresholds, strict F1 on the fixed center windows of the 20 development images:

| Seed | Condition | Original | Static | Dynamic |
| --- | --- | ---: | ---: | ---: |
| 41 | clean | 40.26 | 44.28 | 47.31 |
| 41 | simulated dark | 40.44 | 43.69 | 45.62 |
| 41 | synthetic low contrast | 42.35 | 46.46 | 48.85 |
| 73 | clean | 51.59 | 48.94 | 18.01 |
| 73 | simulated dark | 50.93 | 54.11 | 15.03 |
| 73 | synthetic low contrast | 36.16 | 29.14 | 9.43 |
| 109 | clean | 39.29 | 41.57 | 43.30 |
| 109 | simulated dark | 41.90 | 44.76 | 46.85 |
| 109 | synthetic low contrast | 38.82 | 41.10 | 41.96 |

The dynamic gate beat both the baseline and static arm on all three strict F1s in seeds 41 and 109, with substantially fewer unmatched predictions. But all nine dynamic comparisons lost strict recall; seed 73 collapsed, particularly in dark images (recall −57.17 pp). No arm passed the three-condition tolerant screen at any threshold in any seed. Weight statistics indicate the learned dynamic seed-73 model nearly saturated the coarse scaling (low-contrast coarse mean 1.413, P10/P90 1.415/1.418, std .022), illustrating that bounded weights do not ensure reliable weighting. The sampled weights vary spatially for the other seeds; seed 41 low-contrast coarse P10/P90 .679/1.045.

Paired CPU latency (ms, median / P90) for the actual first dynamic checkpoints, no other training process running:

| Seed | Original fast graph | Static gate | Dynamic gate | Dynamic median / P90 change |
| --- | ---: | ---: | ---: | ---: |
| 41 | 341.2 / 386.8 | 341.9 / 395.8 | 372.6 / 404.1 | +9.20% / +4.47% |
| 73 | 386.7 / 403.7 | 373.3 / 415.3 | 388.9 / 427.2 | +0.57% / +5.81% |
| 109 | 321.3 / 361.3 | 304.4 / 355.9 | 322.1 / 391.0 | +0.25% / +8.22% |

Each seed violates at least one of the 3%/5% latency guards. These timings demonstrate why parameter count cannot substitute for actual inference measurements.

## Corrective coverage-retention experiment

The first result motivates one second, fixed training-only objective, not further gate tuning using test labels. Preserve same dynamic/static architecture, initialization, samples, number of updates and AdamW setup. Replace the first objective with a differentiable approximation of thresholded radius-2 coverage: logistic soft mask with temperature 0.10 around the locked logit threshold, 5×5 max pooling for label coverage. Reward weak-label coverage and suppress high-scoring clear background. Penalize any loss of prior coverage for original labels (weight 4), and increases in near-threshold clear background (weight 4). Keep a small exact-label loss and baseline-logit regularizer. Unlike strict matching, this training proxy does not penalize all duplicates, and max-pool ties can affect gradients. Therefore use the *same* strict dev guards and locked evaluation protocol; do not interpret the training objective as metric attainment.

The retention objective removes the seed-73 collapse. Three-seed mean strict center-window results, at original thresholds:

| Metric | Original | Retained static | Retained dynamic |
| --- | ---: | ---: | ---: |
| Clean F1 | 43.71% | 44.17% | 47.01% |
| Simulated dark F1 | 44.42% | 45.27% | 47.89% |
| Low-contrast F1 | 39.11% | 39.22% | 41.73% |
| Clean strict recall | 71.79% | 70.98% | 69.66% |
| Dark strict recall | 72.27% | 71.14% | 69.22% |
| Low-contrast strict recall | 51.51% | 50.96% | 49.96% |
| Clean strict precision | 33.75% | 34.84% | 38.09% |
| Dark strict precision | 32.74% | 34.17% | 37.52% |
| Low-contrast strict precision | 39.21% | 40.46% | 44.31% |

Mean unmatched strict predictions fall 46,731→36,971 (−20.89%) clean, 44,131→34,384 (−22.09%) dark, 29,684→22,737 (−23.40%) low contrast. All nine seed/condition comparisons have fewer unmatched predictions, but all nine lose strict recall. Seed 73 low-contrast F1 drops from 36.16% to 35.80%; the other eight F1 comparisons improve. **Neither corrective arm passed all tolerant dev constraints at any single threshold for any seed.** No official test or tire prediction was generated, and no claim about actual real-world groove recovery is justified.

For example, the improved dynamic gate's shallow weight in seed 41 low-contrast inputs varies from 0.843 (P10) to 1.066 (P90), its coarse weight from 0.809 to 1.187. Seed 73 remains almost constant (coarse P10/P90 1.230/1.231). This illustrates that the module is capable of spatially dependent weighting but optimization can still learn an almost-static rule in some cases.

### Decision

These are actual learned dynamic gates with eight new parameters, not a fixed-ratio hand adjustment. The retention objective improves the tradeoff over the matched static arm on all three aggregate F1 scores and significantly reduces unmatched predictions, but recall and some latency guardrails are unmet. No replacement, test/tire selection, main-branch or finalized paper changes. Next hypothesis: make the gate explicitly preserve recall and investigate lower-resolution spatial gates to control actual runtime cost rather than assuming eight parameters implies negligible latency.

Retained variant measured latency (same protocol, ms median/P90; seed 73 repeated after a short concurrent test run, table uses the isolated repeat):

| Seed | Baseline | Static | Dynamic | Dynamic median/P90 change |
| --- | ---: | ---: | ---: | ---: |
| 41 | 379.5 / 420.0 | 386.2 / 439.9 | 382.7 / 423.8 | +0.85% / +0.90% |
| 73 | 352.6 / 447.5 | 363.9 / 391.4 | 342.8 / 409.5 | −2.79% / −8.48% |
| 109 | 382.6 / 405.5 | 387.4 / 433.3 | 396.4 / 424.4 | +3.58% / +4.68% |

Runtime varies across sessions and weights; the apparently faster seed is not a proven speedup, and seed 109 exceeds the median budget. The first pass and repeat together support no general speed-nonregression claim.

## Reproduce, opt-in only

```bash
for s in 41 73 109; do
  python -m experiments.train_reliable_fusion "$BIPED_EDGES" "$START" experiments/biped_full_metrics.json "$GATE" --seed "$s"
  python -m experiments.train_reliable_fusion "$BIPED_EDGES" "$START" experiments/biped_full_metrics.json "$RETAIN" --seed "$s" --retain
  python -m experiments.eval_reliable_fusion dev "$BIPED_EDGES" "$START" "$GATE" experiments/biped_full_metrics.json "gate-dev-$s.json" --seed "$s"
  python -m experiments.eval_reliable_fusion dev "$BIPED_EDGES" "$START" "$RETAIN" experiments/biped_full_metrics.json "retain-dev-$s.json" --seed "$s"
done
# Run timing without concurrent training or evaluation:
python -m experiments.eval_reliable_fusion timing "$BIPED_EDGES" "$START" "$RETAIN" experiments/biped_full_metrics.json speed-41.json --seed 41
# Explicit opt-in prediction with a matching checkpoint; existing default unchanged:
python -m experiments.predict input.png "$RETAIN/dynamic-seed41.pth" output.png --model reliable-dynamic --cpu-fast --threads 2
python -m unittest discover -s experiments -q
```

40 repository unit tests passed; explicit learned-checkpoint CLI smoke test exported a correctly aligned 41×35 single-channel PNG. The full metrics, learned gate tensors, sample-level timing and weight summaries are in [biped_reliable_fusion_metrics.json](biped_reliable_fusion_metrics.json). Work executed on cloud CPU only.
