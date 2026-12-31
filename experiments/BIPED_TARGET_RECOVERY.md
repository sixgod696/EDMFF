# Targeted weak-edge recovery with off-band hard-negative control

## Protocol

Same 75,568-parameter reconstructed EDMFF graph, same initial original weights, 100 updates per seed (41/73/109), AdamW lr 0.00015, same six 112px crop stream and same augmentation as the prior matched ordinary and shallow-heavy controls. The old control checkpoints and metrics are reused, not retrained; positive annotation counts exactly match all three prior runs. No published checkpoint or official ODS/OIS/AP claim. A frozen evaluation-mode copy of each baseline computes crop logits; threshold is the previously locked dev threshold (0.59/0.54/0.62). Missed weak positives are annotated weak points with no baseline prediction in the Chebyshev-radius-2 band. Protected points are all annotated positives already covered by the baseline. Hard off-band pixels have no annotation in their radius-2 band and teacher or detached current logit >= threshold logit minus 0.10. These are unmatched candidates, not adjudicated real-world false edges. The original BCE/Dice + side loss remains; one-sided smooth L1 hinge (linear tail, beta 0.25) adds 0.60×recovery to threshold+0.15, 0.80×protection to min(teacher local maximum, threshold+0.15), 0.80×off-band suppression to threshold−0.10. Separately normalize terms per crop; empty selection contributes zero. No new inference module.

## Locked-threshold results

Three-seed means, strict 10 fixed 256px development center windows, all percentages except unmatched counts. Faint interval reflects matching ambiguity, not statistical confidence. Same known and repeatedly queried dev set, not independent validation.

| Arm | Condition | F1 | Precision | Recall | Faint recall interval | Unmatched |
|---|---|---:|---:|---:|---:|---:|
| baseline | clean | 43.71 | 33.75 | 71.79 | 62.22–63.72 | 46731 |
| baseline | dark | 44.42 | 32.74 | 72.27 | 65.04–66.47 | 44131 |
| baseline | lowcontrast | 39.11 | 39.21 | 51.51 | 36.16–37.09 | 29684 |
| control | clean | 43.69 | 30.55 | 78.26 | 70.43–71.64 | 50802 |
| control | dark | 43.74 | 31.88 | 71.39 | 63.80–65.26 | 43760 |
| control | lowcontrast | 45.51 | 38.00 | 62.11 | 43.49–44.85 | 32376 |
| shallow | clean | 40.38 | 26.56 | 84.55 | 78.75–79.75 | 65399 |
| shallow | dark | 41.34 | 27.97 | 79.33 | 73.73–75.21 | 57051 |
| shallow | lowcontrast | 46.49 | 35.43 | 71.46 | 56.04–57.29 | 39702 |
| target | clean | 53.07 | 48.07 | 66.57 | 55.76–60.00 | 23430 |
| target | dark | 51.41 | 44.05 | 64.92 | 57.37–62.03 | 23592 |
| target | lowcontrast | 49.19 | 59.09 | 49.24 | 32.22–36.91 | 12133 |

All 9 target groups reduce unmatched predictions compared with original; strict F1 improves 8/9, but strict recall regresses in 7/9. Only 2/9 pass the full strict guard including robust faint coverage; neither passes the full-frame tolerant guard. Target full-frame tolerant mean F1 changes clean 68.66→69.18, dark 68.15→67.12, lowcontrast 62.70→66.52, and mean precision decreases in all 3 conditions. No seed passes all quality gates at the locked thresholds. Center-window improvement does not establish full-frame robustness.

## Equal-count ranking diagnostic

On exactly the same center windows, choose the top scores at the other model’s locked prediction count (per window); this is an explanatory control, not an inference rule. Both original locked reports reproduced exactly for all nine groups. F1 uses actual one-to-one matches. Faint delta interval (pp) is target lower minus baseline upper through target upper minus baseline lower.

| Budget | Condition | Baseline F1 | Target F1 | Mean faint delta bound |
|---|---|---:|---:|---:|
| baseline | clean | 43.71 | 47.02 | +5.70 to +9.72 |
| baseline | dark | 44.42 | 47.86 | +6.25 to +11.22 |
| baseline | lowcontrast | 39.11 | 46.00 | +8.83 to +12.96 |
| target | clean | 50.63 | 53.07 | +0.81 to +7.61 |
| target | dark | 50.20 | 51.41 | +1.10 to +8.53 |
| target | lowcontrast | 43.99 | 49.19 | +1.49 to +7.88 |

At the original prediction budget the target model wins strict F1 in all 9 groups, and its faint recall improves independently of assignment ambiguity in 7/9 (seed 73 clean/dark overlap). At target budget, 6/9 win. This is stronger evidence of genuine spatial ranking improvement on the reused development windows, not merely reducing counts, but does not solve the fixed-threshold coverage loss or full-frame precision. No new weight is accepted; no test/tire image used for selecting parameters; no latency claims. One justified next diagnostic is a locked, predeclared *single global threshold per seed* feasibility check on all development conditions/full-frame gates (not per-image top K or test tuning), or identify spatial regions of full-frame vs center disagreement. If this cannot preserve every gate, change training rather than sweeping thresholds repeatedly.

## Reproduce

```sh
python -m unittest experiments.test_target_recovery
python -m experiments.train_target_recovery DATA BASE_WEIGHTS PRIOR_DEV_JSON TARGET_WEIGHTS --seed 41
python -m experiments.eval_target_recovery DATA TARGET_WEIGHTS PRIOR_DEV_JSON SCALE_DEV_JSON OUTPUT --seed 41
python -m experiments.audit_target_count DATA BASE_WEIGHTS TARGET_WEIGHTS OUTPUT COUNT_JSON --seed 41
```

Repeat 73/109. Two focused unit tests passed, and the equal-count diagnostic asserted exact locked metric reproduction. [Full metrics](biped_target_recovery_metrics.json).
