# Strict faint-edge assignment audit (development only)

The retained dynamic fusion and its original reconstructed BIPEDv2 baseline were replayed on the same 10 center windows (256 px) for seeds 41, 73, 109; clean, synthetic dark, and synthetic local-contrast compression. Locked thresholds: 0.59/0.54/0.62. The equal-center-count arm repeats the prior ranking audit, retaining the dynamic predicted count. Every original strict report matched the saved placement audit exactly. This is not the published EDMFF checkpoint, official ODS/OIS/AP, a new independent validation set, or a tire result.

## Why measure an interval?

Strict maximum-cardinality one-to-one matching at Chebyshev radius 2 does not uniquely assign credit to faint versus other reference labels. With one prediction between two equidistant labels, aggregate F1 is unchanged while strict faint recall can be either 0% or 100%. Let M be maximum matching to all labels, F to faint labels only, O to other labels only. Among maximum-cardinality matchings the exact attainable faint-hit interval is [M−O, F]. A maximum matching to the faint (or other) subset extends via augmenting paths without unmatching an already matched label. Summing bounds across the locked windows gives the pooled interval. Candidate minus baseline is conservatively bounded by [candidate lower − baseline upper, candidate upper − baseline lower]. This changes no aggregate F1, precision, recall, or unmatched count and does not affect tolerant faint coverage or geometric reachability.

## Replay results

Strict faint recall intervals (%); delta interval is percentage points. Positive lower bound means a gain robust to matching ambiguity.

| Seed | Mask selection | Condition | Baseline | Dynamic | Delta |
|---:|---|---|---:|---:|---:|
| 41 | locked | clean | 74.67–75.39 | 72.29–73.40 | -3.10 to -1.27 |
| 41 | locked | dark | 69.93–70.66 | 67.69–68.73 | -2.96 to -1.20 |
| 41 | locked | lowcontrast | 59.97–60.64 | 58.40–59.23 | -2.23 to -0.74 |
| 41 | equal_center_count | clean | 70.57–71.60 | 72.29–73.40 | +0.69 to +2.82 |
| 41 | equal_center_count | dark | 65.46–66.62 | 67.69–68.73 | +1.07 to +3.27 |
| 41 | equal_center_count | lowcontrast | 56.98–57.79 | 58.40–59.23 | +0.61 to +2.25 |
| 73 | locked | clean | 44.80–48.08 | 41.50–45.51 | -6.58 to +0.71 |
| 73 | locked | dark | 59.46–62.12 | 54.30–57.94 | -7.82 to -1.52 |
| 73 | locked | lowcontrast | 11.14–12.56 | 10.44–11.99 | -2.13 to +0.85 |
| 73 | equal_center_count | clean | 41.11–44.92 | 41.50–45.51 | -3.42 to +4.40 |
| 73 | equal_center_count | dark | 53.83–57.41 | 54.30–57.94 | -3.11 to +4.12 |
| 73 | equal_center_count | lowcontrast | 10.23–11.68 | 10.44–11.99 | -1.25 to +1.76 |
| 109 | locked | clean | 67.18–67.71 | 65.65–66.26 | -2.06 to -0.93 |
| 109 | locked | dark | 65.73–66.62 | 63.18–64.28 | -3.44 to -1.45 |
| 109 | locked | lowcontrast | 37.36–38.06 | 35.60–36.51 | -2.46 to -0.86 |
| 109 | equal_center_count | clean | 64.94–65.59 | 65.65–66.26 | +0.06 to +1.32 |
| 109 | equal_center_count | dark | 62.67–63.70 | 63.18–64.28 | -0.52 to +1.61 |
| 109 | equal_center_count | lowcontrast | 35.16–36.00 | 35.60–36.51 | -0.41 to +1.35 |

Locked masks: 7/9 groups show a definite decline, 2/9 are ambiguous, none proves a gain. Equal-count masks: seed 41 shows a definite gain in all three conditions and seed 109 in clean; the other five comparisons overlap. Thus ranking contains real but limited weak-edge signal: it is not robust across all seeds and has not overcome the recall loss at locked operating thresholds. The low-contrast equal-count gain in seed 41 is 0.61–2.25 pp, not an improvement in actual locked-threshold recall. The existing release decision remains unchanged. Next priority is upstream weak-edge evidence with protected recall, not increasing gate range or changing thresholds to optimize this reused development set.

## Reproduction

From the research checkout, using the existing retained dynamic checkpoints and prior placement JSON:

```sh
python -m unittest experiments.test_faint_assignment
python -m experiments.audit_faint_assignment DATA RETAINED_WEIGHTS PLACEMENT_JSON OUTPUT --seed 41
```

Repeat for 73 and 109. Four dedicated unit tests passed (ambiguous, isolated, empty and forced assignments); all 36 locked/equal-count variant-condition-seed aggregate reports matched their prior strict values. [Metrics](biped_faint_assignment_metrics.json) contain the pooled and per-window interval evidence. No inference-time code, weights, default behavior, held-out selection, or paper was changed. No inference speed claim: two additional metric matching calls per mask happen solely in evaluation.
