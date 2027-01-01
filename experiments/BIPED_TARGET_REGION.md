# Same-mask strict/tolerant and region decomposition (development only)

## Why

The prior target-recovery experiment improved strict center precision while full-frame tolerant precision often regressed. These comparisons change scorer, image region and membership simultaneously. We replay the same exact reconstructed baseline and target checkpoints (no new training), same 20 dev images, 10 fixed 256px center windows (even IDs), same locked thresholds .59/.54/.62 and conditions clean/synthetic dark/grayscale low contrast. Both scorers on the exact same center masks; tolerant on the same 10 whole frames then other 10 separately. Predeclared full-frame strict cases: seed 109 low contrast (opposite precision direction), seed 73 dark (negative F1 control). For this diagnostic only, graph cap 400,000 predictions / 300,000 labels per individual frame. No skips in those two cases. All nine center strict counts and both old full-frame histogram reports reproduced exactly; up to two float threshold-equality pixels differ between direct mask and histogram in seed 41, explicitly logged. No new inference cost, benchmark or holdout/tire test.

With p predictions, g labels, a near-label predictions, b labels with nearby prediction and m maximum one-to-one matches at Chebyshev radius 2: p-m=(p-a)+(a-m) and g-m=(g-b)+(b-m). The first terms are off-band predictions and uncovered labels, the second terms are near-label competition; these are not adjudicated false edges or verified visual duplicates.

## Precision decomposition

Target minus baseline percentage points. Each column compares the same paired image membership and region. Full off-band counts combine all 20 frames.

| Seed | Condition | Center strict P | Same center tolerant P | Same ten full-frame tolerant P | All twenty full-frame tolerant P | All full-frame off-band count (base→target) |
|---|---|---:|---:|---:|---:|---:|
| 41 | clean | +13.47 | +1.26 | +2.86 | +2.88 | 724,860→392,570 |
| 41 | dark | +16.11 | +2.62 | +2.82 | +0.59 | 606,895→384,952 |
| 41 | lowcontrast | +17.68 | +2.61 | +3.37 | +3.70 | 436,291→199,587 |
| 73 | clean | +14.85 | -1.39 | -0.07 | -1.46 | 302,966→203,049 |
| 73 | dark | +5.70 | -14.91 | -7.14 | -8.37 | 445,842→302,107 |
| 73 | lowcontrast | +19.97 | +0.98 | -3.12 | -3.48 | 82,713→72,440 |
| 109 | clean | +14.66 | -6.07 | -3.84 | -4.06 | 763,923→570,899 |
| 109 | dark | +12.13 | -9.00 | -6.04 | -5.77 | 654,957→502,253 |
| 109 | lowcontrast | +22.00 | -4.09 | -4.91 | -3.85 | 392,391→303,231 |

Seed 109 all three conditions and seed 73 clean/dark already show opposite precision direction on **identical center masks**. Seed 73 low contrast flips when changing region, before changing image membership. Absolute full-frame off-band predictions fall in all 9 groups, center near-label competition falls in all 9. In the five same-center sign flips, the fraction of predictions near a label falls despite a lower absolute count of off-band detections; dropping competing near-label predictions changes the tolerant denominator. This is a metric distinction rather than evidence of a worse absolute off-band count. It does not prove any candidate passes overall quality.

## Two full-frame strict checks

| Seed/condition | Image group | Strict P delta | Strict R delta | Strict F1 delta | Tolerant P delta | Off-band | Near-prediction competition |
|---|---|---:|---:|---:|---:|---:|---:|
| 109/lowcontrast | center_even | +22.00 | +12.10 | +19.64 | -4.09 | 8,903→7,745 | 26,086→9,204 |
| 109/lowcontrast | full_even | +18.76 | +10.32 | +17.59 | -4.91 | 170,318→143,274 | 325,270→115,225 |
| 109/lowcontrast | full_odd | +20.14 | +9.91 | +19.62 | -2.97 | 222,073→159,957 | 380,469→125,595 |
| 109/lowcontrast | full_all | +19.51 | +10.11 | +18.64 | -3.85 | 392,391→303,231 | 705,739→240,820 |
| 73/dark | center_even | +5.70 | -21.08 | -5.09 | -14.91 | 14,872→12,765 | 10,657→977 |
| 73/dark | full_even | +9.32 | -15.44 | -0.61 | -7.14 | 214,823→150,948 | 114,066→15,933 |
| 73/dark | full_odd | +9.76 | -20.02 | -2.03 | -9.65 | 231,019→151,159 | 134,677→12,595 |
| 73/dark | full_all | +9.60 | -17.74 | -1.28 | -8.37 | 445,842→302,107 | 248,743→28,528 |

Seed 109 low contrast strict gains extend to both groups of full frames (+18.64 pp pooled F1; all 20 dev, not held-out); absolute off-band count falls 392,391→303,231 and near-prediction competition 705,739→240,820. Seed 73 dark remains a negative control: strict full-frame recall −17.74 pp and F1 −1.28 pp, despite fewer off-band and competing hits. An improved strict scorer is not permission to ignore recall or change acceptance rules.

## One global threshold feasibility test

Predeclared original threshold grid 0.01–0.99 using the original tolerant gates across all three conditions and one shared threshold per seed, then strict gates including robust faint assignment. Seed 41 and 73 have zero tolerant-feasible thresholds; seed 109 only .65, which fails strict recall in all three (−10.82, −15.22, −5.10 pp), and strict faint lower versus baseline upper (−16.49, −20.59, −8.43 pp). No qualifying checkpoint. No more global threshold searches on these weights. Next target: improve recall on the seed73 dark and other missed labels without restoring near-band competing predictions; consider a paired phase/head audit or training objective that targets topology and margins rather than increasing all predicted edge counts. Keep existing full-frame tolerant gates as well as strict and latency checks; do not chase tolerant precision by intentionally thickening outputs.

## Reproduce

```sh
python -m unittest experiments.test_target_region
python -m experiments.audit_target_region DATA BASE_WEIGHTS TARGET_WEIGHTS PRIOR_TARGET_DEV_JSON OUTPUT --seed 109
```

Repeat for seeds 73 and 41. Three unit tests passed; exact replay assertions as above. Metrics contain per-image counts, identical-mask decomposition, histogram boundary differences, and feasible gate values. [Metrics](biped_target_region_metrics.json). No change to weights, architecture, main or paper.
