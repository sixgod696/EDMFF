# Training-only side-supervision allocation probe

This experiment addresses missing faint edges before fusion without adding parameters or inference operations. Same reconstructed BIPEDv2 baseline for each seed (not the missing published EDMFF checkpoint), 100 updates, six 112×112 crops per step, same train-only crop/augmentation stream and AdamW initialization per arm (lr 0.00015). Two grayscale-compressed crops and four clean/dark RGB crops per batch. The unchanged original BCE/Dice + side BCE objective is shared; the extra term is positive-only logistic loss on annotated positives at or below each transformed crop’s median RGB gradient. Each nonempty eligible crop is normalized by its faint-positive count; empty crops contribute zero. Added coefficients shallow/middle/coarse are (2,1.5,1), (1.5,1.5,1.5), (1,1.5,2), multiplied by 0.06, with total mass 0.27 in all three arms. Control has no extra loss. Equal coefficient mass is not equal gradient norm. No change to the inference graph (75,568 parameters), weights or defaults of original model, or the published paper. This is a training supervision ablation, not BDCN or a new dynamic gate.

## Fixed-threshold screen

The 20-image development split and 10 fixed center windows were reused; threshold locked to reconstructed baseline per seed (0.59 / 0.54 / 0.62), clean, synthetic dark and grayscale low local contrast. All nine baseline strict reports matched prior runs exactly. Strict faint recall is bounded across maximum-cardinality assignments (not a confidence interval). Three-seed means in percent, unmatched counts rounded:

| Arm | Condition | Strict F1 | Precision | Recall | Strict faint recall interval | Unmatched predictions |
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
| uniform | clean | 39.16 | 25.43 | 85.42 | 79.71–80.64 | 69923 |
| uniform | dark | 39.62 | 26.26 | 80.70 | 75.39–76.55 | 63179 |
| uniform | lowcontrast | 45.03 | 34.48 | 69.99 | 53.44–54.81 | 40940 |
| coarse | clean | 38.15 | 24.46 | 86.77 | 81.47–82.38 | 74652 |
| coarse | dark | 38.26 | 24.98 | 81.92 | 76.92–77.90 | 68732 |
| coarse | lowcontrast | 44.58 | 33.58 | 71.26 | 55.33–56.63 | 42909 |

The shallow-heavy arm has the strongest average low-contrast F1 (46.49 vs baseline 39.11 and matched control 45.51), and its faint-hit interval shifts up 18.96–21.14 pp relative to the baseline mean interval. This is not uniformly robust: seed 41 low-contrast strict faint interval declines (59.97–60.64 to 56.40–57.05), whereas seed 73 and 109 show definite increases. Extra weak positives substantially increase unmatched predictions; shallow-heavy clean and dark strict F1 regress in all three seeds. The coarse arm offers the highest average clean/dark recall but the most unmatched predictions. Unchanged training continuation alone has considerable low-contrast improvement, so the full shallow-vs-original gain cannot be attributed to allocation. No candidate passes the locked three-condition strict guard (all strict precision/recall/F1 nondecrease, unmatched nonincrease, new faint lower >= old faint upper); 2 of 36 individual candidate-condition groups pass. The baseline self comparison is not a candidate gate and can be false when its matching interval has nonzero width.

This supports a constrained upstream strategy rather than treating all faint positives as deserving stronger votes: train only on poorly covered annotated positives while explicitly penalizing off-band additions, preserving previously correct edge coverage and comparing against matched ordinary continuation. The coarse-only or shallow-only scheme is not promoted. This is a fixed-threshold screen only, not a full-frame calibration, held-out, tire, or official ODS/OIS/AP result. No benchmark latency measured: architecture and parameter count are unchanged but timing requires measurement.

## Reproduction

```sh
python -m unittest experiments.test_scale_supervision
python -m experiments.train_scale_supervision DATA BASE_WEIGHTS WEIGHTS --seed 41 --steps 100
python -m experiments.eval_scale_supervision DATA BASE_WEIGHTS WEIGHTS PRIOR_DEV_JSON OUTPUT --seed 41
```

Repeat for 73 and 109. Two new tests passed; the archived baseline strict reports were reproduced in all nine groups. Full per-seed metric and training counts: [metrics](biped_scale_supervision_metrics.json).
