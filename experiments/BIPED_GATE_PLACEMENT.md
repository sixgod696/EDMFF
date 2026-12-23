# Does the retained dynamic gate put the right weights in the right places?

This development-only diagnostic isolates spatial placement from different learned average scaling or predicted-edge counts. It does not train or promote another model.

Use the three retained dynamic checkpoints from [the preceding experiment](BIPED_RELIABLE_FUSION.md), all three image conditions and the ten fixed center windows. Run the actual model on each full image, capture the padded three signed votes and learned paired deltas, and compare:
- **Aligned:** actual learned deltas at their original locations.
- **Mean:** broadcast the same image's spatial mean deltas, preserving the image's average weights.
- **Shuffled:** jointly permute both deltas within the padded image, preserving the joint distribution and average but breaking their local placement. Three fixed RNG seeds (1103, 2393, 7253), fixed image/condition offsets.
- **Original:** no deltas, same original frozen features and fusion.

The replay logits matched actual logits exactly; locked aligned and original strict counts reconcile exactly with the previous report. First compare at original per-seed thresholds, then select the highest scores in every fixed center window at the exact aligned predicted-pixel count, with deterministic row-major tie handling. Equal-count selection is a diagnostic, not a deployable threshold or new test set.

## Matched prediction count

Three-seed means (strict radius-two one-to-one F1 in percent; no official ODS/OIS/AP):

| Condition | Original at same count | Mean weights | Shuffled weights (three runs mean) | Aligned |
| --- | ---: | ---: | ---: | ---: |
| Clean | 46.59 | 46.72 | 46.85 | 47.01 |
| Simulated dark | 47.36 | 47.49 | 47.60 | 47.89 |
| Low local contrast | 41.09 | 41.26 | 41.33 | 41.73 |

The aligned model improves all nine strict F1 comparisons vs its original equal-count map, all nine vs the per-image mean, and seven of nine vs each shuffled replicate. Seed 73 clean/dark are the exceptions (all three shuffled replicates slightly outperform alignment). At identical predicted counts, higher strict F1 implies more matched and fewer unmatched predictions. Average gain vs equal-count original is only 0.42–0.64 pp, much smaller than the original fixed-threshold improvement (2.62–3.47 pp). Thus much of the apparent benefit can be obtained by changing the prediction budget, not spatial reliability alone; there is a small real placement signal on this repeatedly used development set.

For low contrast, tolerant faint-annotation coverage at matched count averages 36.95% original, 37.13% mean, 37.25% shuffled, 37.76% aligned. These are many-to-one label coverage, not strict faint recall. All fixed-threshold counts and each shuffle replication are included in the metrics. The controls are causal perturbations of the same learned gate, not independently trained deployable models.

## Optimistic ceiling of this particular bounded gate

With fixed signed votes s,m,c and independent deltas in [-0.25,+0.25], the pre-Smish midpoint is s+m+c and extreme deviation is 0.25*(abs(s-c)+abs(m-c)). At the original positive score thresholds, those bounds determine a superset P of possible predictions and subset F of forced predictions (outward 1e-6 probability slack). For a fixed window, let M(X) be strict maximum-cardinality matching on prediction set X and N be its reference count. Then recall ≤ M(P)/N, unmatched ≥ |F|−M(F), F1 ≤ 2M(P)/(N+M(P)+|F|−M(F)). The same inequalities hold with summed counts across windows. The F1 formula is attainable only in the *optimistic independent optional-pixel relaxation*, not in the shared learned gate. All actual masks were contained between F and P.

| Seed | Low-contrast strict recall optimistic ceiling | Low-contrast strict F1 optimistic ceiling | Faint labels currently beyond radius 2 | Of those impossible even under relaxed gate |
| --- | ---: | ---: | ---: | ---: |
| 41 | 78.70% | 54.77% | 5,119 | 3,987 (77.9%) |
| 73 | 31.08% | 47.34% | 11,461 | 11,035 (96.3%) |
| 109 | 59.11% | 47.65% | 8,238 | 7,397 (89.8%) |
| Combined | — | — | 24,818 | 22,419 (90.3%) |

Unlike the preceding loose shallow-logit ceiling, this bound is informative for this *specific* two-delta gate with frozen votes and locked thresholds. Over 90% of its currently missed faint low-contrast annotations are outside the possible-prediction neighborhood even under independent, optimally chosen deltas. This does not constrain a change in feature learning, the original fusion parameters, a different delta range, or a separately calibrated threshold. It also does not establish a hard limit for the published model or the real tire. A narrower/faster version of the current bounded gate with identical fixed votes cannot recover these annotations at the locked thresholds. In particular seed 73's low-contrast ceiling recall of 31.08% is only modestly above its reconstructed baseline's 26.32%.

**Decision:** preserve the small placement benefit as a research finding, but do not prioritize reducing this gate's compute alone as a route to weak-edge recovery. The next research step should improve the signed evidence feeding the gate or test genuinely different learned fusion support, while protecting ordinary accuracy and speed. No held-out or tire data accessed, no new weights or timing claim.

```bash
for s in 41 73 109; do
  python -m experiments.audit_gate_placement "$BIPED_EDGES" "$RETAIN" "retain-dev-$s.json" "placement-$s.json" --seed "$s"
done
python -m unittest experiments.test_gate_placement -v
```

Three dedicated placement/ceiling tests passed. Raw results: [biped_gate_placement_metrics.json](biped_gate_placement_metrics.json).
