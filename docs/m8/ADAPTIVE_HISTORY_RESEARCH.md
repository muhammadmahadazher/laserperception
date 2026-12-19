# Adaptive point-cloud history selection

**Research hypotheses for review.** These experiments sit outside frozen M8 S2.
No training, new inference, sensor-transfer result or novelty claim is implied.
See the [roadmap](../ROADMAP.md) for the related VADet and MSF approaches
and [sizing controls](M8_S2_OCCUPANCY_CONTROLS.md) for the exploratory latency evidence.

## Design shared by the five experiments

Use licensed sequences with timestamps, calibrated poses, sensor specifications,
3D labels and motion or track annotations for evaluation. Preserve current points
and source ordering. Use past and present inputs only at runtime. Split by sequence
before tuning and hold out an entire LiDAR configuration for transfer. Match the
detector, postprocessing, input precision and historical span across policies.
Lock evaluation bins, minimum meaningful gains, uncertainty method and allowable
regression margins on development data before testing. Report paired sequence-level
differences and uncertainty. Do not count repeated frames as extra samples.

Prioritize pedestrian misses, occluded targets, distant objects, sparse returns,
moving targets and bad pose estimates. Include each sensor's range and return
density. Report precision, recall, F1, false positives per frame and localization
error by class and range. Include preprocessing, data movement, detector and total
p50/p95 latency, peak memory, point utilization and deadline misses. Report a
failed or uncertain test when uncertainty does not support the prespecified gain.

## H1 · Complete sweeps may preserve useful geometry

- **Test and data.** On the same time-aligned sequences compare regularly spaced
  whole historical sweeps with deterministic thinning across more sweeps. Use each
  whole-sweep choice's actual row count as the exact budget for its thinned pair.
  Control the oldest timestamp and lag encoding. Include nearest-only, seeded random
  and spatially stratified thinning.
- **Decision.** Test for higher matched-budget recall and F1 with comparable false
  positives, especially for sparse pedestrians. Reject the proposed advantage if
  it vanishes across held-out sequences or depends on differing point counts.
- **Compute and deployment.** CPU replay first, then one fixed-detector evaluation
  per frame, policy and locked budget under separate approval. Whole-sweep selection
  could avoid expensive point sampling but may produce variable workloads.

## H2 · Occupancy may improve latency prediction

- **Test and data.** Collect repeated synchronized timings, raw row counts and
  analytical occupied-pillar counts on more scenes and sensor layouts. Compare
  intercept, points, occupancy, arm indicator, arm plus occupancy and points plus
  occupancy. Fit within point-count bands. Hold all variants of each frame together,
  combine shared geometry in a sensitivity analysis and test on unseen sensors.
- **Decision.** Require lower held-out mean absolute error and fewer p95 budget
  overruns after paying for occupancy estimation. Reject if the benefit disappears
  within bands, under shared-geometry controls or on the unseen sensor.
- **Compute and deployment.** Start with CPU regression on archived timings.
  New device timings require separate approval and randomized execution order.
  An inexpensive predictor could enforce a real-time history budget.

## H3 · Visibility and motion consistency may identify stale geometry

- **Test and data.** Use timestamped tracks, occlusion labels and pose residuals.
  Compare a causal visibility filter, motion-consistency filter and both together
  against age-only, range-only and unfiltered history at equal point budgets.
  Evaluate on turns, disocclusions, pose noise and crossing pedestrians.
- **Decision.** Measure ghost false positives, moving-target center error and recall.
  Reject if suppressing stale returns costs more recall than allowed, or if age
  alone gives the same gain.
- **Compute and deployment.** Bound CPU work with a rolling spatial index and a
  fixed lookback. Profile the extra memory and latency before approved detector
  replay. Fall back to recent history when motion estimates are unreliable.

## H4 · Regional allocation may transfer across LiDAR sensors

- **Test and data.** Lock a region-specific history budget on one sensor and test
  on a different scan pattern and density. Compare global fixed history, complete
  sweeps, uniform thinning, random allocation and global occupancy control at
  equal point and separately equal measured time budgets.
- **Decision.** Require an improved accuracy–latency tradeoff on the held-out
  sensor with pedestrian and far-range safeguards. Reject if the gain depends on
  sensor-specific retuning or disappears after including selection costs.
- **Compute and deployment.** Reuse CPU feature summaries and run a bounded
  policy-by-budget grid on each target device under separate authority.
  Measure regional starvation, per-frame allocation variance and controller cost.

## H5 · Lightweight preprocessing may help a fixed detector

- **Test and data.** Freeze the selector and replay identical sequences through
  two separately approved, pretrained detector interfaces without retraining.
  Compare unmodified input, recent-only and a simple fixed cap. Check feature
  compatibility, deterministic ordering and causal operation before inference.
- **Decision.** Require reproducible end-to-end savings at the prespecified
  accuracy floor across both interfaces. Reject detector independence if the rule
  requires detector internals, retraining or per-model retuning.
- **Compute and deployment.** Benchmark a bounded-memory CPU implementation
  with the candidate deployment processor and realistic streaming rates. Budget
  one approved replay per detector, policy and sequence. Report cold startup,
  steady-state memory, queue growth and missed frame deadlines before integration.
