# Distinct matched-support retention (2027-01-02)

## Hypothesis and preregistered comparison

The prior [region audit](BIPED_TARGET_REGION.md) found that seed 73 dark lost 119,224 strict full-frame matches. The net label-side decomposition is 28,569 more labels without any nearby prediction and 90,655 more labels competing for one predicted position. Even perfect assignment of its 316,635 on-band points cannot attain the baseline 407,331 matches. Pooled retention can protect nearby coverage without preserving distinct points. This does not prove that the pooling objective is the sole cause.

Replace **only** the pooled retention term in [target recovery](BIPED_TARGET_RECOVERY.md) with a floor on distinct prediction pixels in one deterministic maximum-cardinality teacher/annotation matching (Chebyshev radius 2 on each training crop). If every selected pixel survives, that matching remains feasible on that exact crop. It is not a distance-minimizing or uniquely optimal matching, and might preserve thick or imperfect edges near annotation. Not a guarantee after optimization or on new images. Recovery at missed faint labels, hard off-band negatives, base supervision, coefficients (.60/.80/.80), optimizer and LR stay the same. Direct floor is min(teacher logit, locked threshold logit + .15). No changes to model, inference or 75,568 parameters.

Predeclared 100 updates per seed (41/73/109), six 112px crops, same reconstructed starting state, teacher, 180 training images, RNG stream 31711+seed, AdamW .00015. No test/tire tuning, no threshold sweep; locked thresholds .59/.54/.62. New sample SHA256 and counts are in the metrics; exact positive and missed count agreement with old training logs verifies the paired recipe, although the previous arm did not record hashes. Hard-negative masks can differ with student scores. Compare original baseline and previous target arm. Always use same 20 development images, same ten fixed 256px centers, clean/dark/local-gray stress, strict one-to-one with faint assignment-invariant bounds and whole-frame tolerant metrics. Exact full-frame strict matching on the two previous predeclared conditions only (73 dark and 109 lowcontrast); graph cap unchanged, no skips. All data reused development, not official ODS/OIS/AP. The actual published checkpoint is unavailable.

## Locked development results

Three-seed mean (%); each entry baseline / prior target / direct distinct support. Unmatched is mean predicted points minus exact matches, not an adjudicated visual false-alarm count.

| Condition | Strict precision | Strict recall | Strict F1 | Strict faint bounds | Unmatched |
|---|---:|---:|---:|---:|---:|
| Clean | 33.75/48.07/39.89 | 71.79/66.57/74.66 | 43.71/53.07/48.44 | 62.22–63.72 / 55.76–60.00 / 65.39–67.67 | 46,731/23,430/39,260 |
| Dark | 32.74/44.05/39.65 | 72.27/64.92/72.69 | 44.42/51.41/49.27 | 65.04–66.47 / 57.37–62.03 / 65.84–68.92 | 44,131/23,592/35,314 |
| Lowcontrast | 39.21/59.09/49.29 | 51.51/49.24/59.21 | 39.11/49.19/46.47 | 36.16–37.09 / 32.22–36.91 / 43.35–45.22 | 29,684/12,133/23,832 |

Strict F1 vs original improves in all 9 groups, strict recall in 6/9; all 9 recall improve vs prior target. All 9 strict precision improve and unmatched decline vs original, but precision often lower than aggressive target. All 3 seed73 strict recall values remain lower than baseline. Strict guard requires all precision/recall/F1/nonincrease in unmatched and candidate faint lower >= baseline faint upper; 5/9 strict pass (41 clean/dark; 109 clean/dark/lowcontrast). Tolerant guard only 41 lowcontrast and 73 lowcontrast pass (2/9); no combined group qualifies. In particular seed109 gains recall but whole-frame tolerant precision still falls. No replacement.

| Seed | Condition | Baseline F1/recall (%) | Prior target | Distinct |
|---|---|---:|---:|---:|
| 41 | clean | 40.26/83.38 | 51.98/74.20 | 48.02/86.82 |
| 41 | dark | 40.44/74.53 | 55.14/74.27 | 49.90/80.67 |
| 41 | lowcontrast | 42.35/73.87 | 51.53/56.50 | 51.17/76.03 |
| 73 | clean | 51.59/55.37 | 52.96/45.61 | 53.69/50.47 |
| 73 | dark | 50.93/65.50 | 45.84/44.42 | 53.01/53.91 |
| 73 | lowcontrast | 36.16/26.32 | 37.58/24.78 | 37.91/25.78 |
| 109 | clean | 39.29/76.62 | 54.26/79.89 | 43.62/86.68 |
| 109 | dark | 41.90/76.79 | 53.23/76.08 | 44.89/83.48 |
| 109 | lowcontrast | 38.82/54.36 | 58.46/66.45 | 50.33/75.82 |

## Full-frame strict checks

| Group | Metric | Baseline | Prior target | Distinct |
|---|---|---:|---:|---:|
| 73 dark | F1 | 45.92% | 44.63% | 49.48% |
| | Recall | 60.60% | 42.86% | 48.95% |
| | Matches | 407331 | 288107 | 329032 |
| | On-band | 656074 | 316635 | 390951 |
| | Off-band | 445842 | 302107 | 266733 |
| | No-neighbor labels | 222024 | 250593 | 247291 |
| | Near-label competition | 42855 | 133510 | 95887 |
| 109 lowcontrast | F1 | 36.38% | 55.03% | 46.08% |
| | Recall | 58.56% | 68.67% | 77.66% |
| | Matches | 393657 | 461631 | 522065 |
| | On-band | 1099396 | 702451 | 1123487 |
| | Off-band | 392391 | 303231 | 470223 |
| | No-neighbor labels | 266465 | 129698 | 112556 |
| | Near-label competition | 12088 | 80881 | 37589 |

73 dark restores 40,925 of the prior 119,224 lost matches (34.3%), by 3,302 fewer no-neighbor labels and 37,623 fewer near-label competition; still 78,299 below baseline, and even on-band count is 16,380 below baseline matching cardinality. Distinct vs target full-image F1 rises on all 20 images, strict recall on 18/20, off-band count falls on 16/20, both recall nondecrease and off-band nonincrease on 14/20. Vs baseline F1 rises on 16/20, recall on 0/20, off-band count falls on 19/20. RGB_114 vs prior recovers 12.68 pp recall, but off-band +2,901; RGB_197 recall +10.37 pp / off-band −3,675; RGB_032 recall −2.41 pp. On 109 lowcontrast vs original, F1 and recall improve 20/20, but only 2/20 off-band reductions (and absolute off-band increases overall). Vs prior target, recall improves 20/20 but F1 declines and off-band rises 20/20. RGB_114 strict recall gains 16.09 pp vs prior, off-band +10,395. No inference claim or visually confirmed false positives: distance from available annotation is not adjudicated truth.

## Decision

The capacity-directed training change has an interpretable real development signal, rather than only changed threshold: recall improves vs prior across all nine groups and seed73 dark matching competition decreases substantially, while precision/recall tradeoffs still block acceptance. Seed73 remains a specific failure and seed109 lowcontrast now incurs full-frame extra off-band points. No held-out/tire access or latency benchmark, no checkpoint/default promotion. Architecture unchanged does not prove measured latency. Next consider separating the initial/teacher/threshold bundle from the paired crop stream (cross 73 and 109 streams under identical recipe) before another loss sweep if informative; preserve the same guardrails. The user requests reliable dynamic fusion, but first ensure distinct upstream support.

Reproducible training/evaluation code: `train_distinct_support.py`, `eval_distinct_support.py`; `test_distinct_support.py` checks the exact matching subset cardinality and independent gradients. [Raw development metrics](biped_distinct_support_metrics.json), including per-image counts and training manifests.

Cloud test suite: 59 tests passed (including the three new matching/gradient tests); actual training and evaluation completed for all three seeds.
