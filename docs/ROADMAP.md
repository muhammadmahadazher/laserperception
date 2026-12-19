# Roadmap

Current operational state is centralized in [PROJECT_STATUS.md](PROJECT_STATUS.md). This roadmap
records milestone order without rewriting frozen protocols or evidence.

| Milestone | Status | Scope |
|---|---|---|
| M1 | Historical, complete | Official pretrained PointPillars FP32 integration and evidence |
| M2 | Historical, complete | TensorRT FP16 parity and repaired performance comparison |
| M3 | Historical, complete | ROS 2 deployment and deterministic exact-fast voxelization |
| M4.5 | Historical, complete | NumPy multi-sweep builder and raw PointCloud2/tf2 boundary |
| M5 | Conditional, inactive | Jetson work requires hardware and separate activation |
| M6 | Historical, complete | KITTI Raw cross-domain and projected-reference ROS validation |
| M7 | Historical, complete | Controlled history-mechanism measurement |
| M8 | Active | DSVT-Pillar + TransFusion Detector V2 research |

## M6 — complete

M6 remains closed and historical. Its final projected-reference ROS integration reproduced
860/860 unique live conditions exactly while preserving the original R2 failure and diagnosis.
M5 remains conditional and inactive; completing M6 did not activate it.

## v0.4.0 platform release

v0.4.0 releases engineering already merged since v0.3.0:

- P0 model manifests, registry, exact input contracts, validation, and CPU dry-run planning;
- P1 guarded PointPillars and DSVT backend construction;
- P2 deterministic CPU multi-object tracking over timed saved detections;
- P3 immutable semantic results and CPU confusion/IoU evaluation;
- P4 eight reviewed data-adapter paths and local inspection;
- provider-neutral worker and Drive-backed persistence tooling; and
- M8 external-runtime readiness and fail-closed preflight/evidence improvements.

## M8 — active

M8 selected DSVT-Pillar with a TransFusion head through P1-E and froze the P1-S1 protocol. See
[PROJECT_STATUS.md](PROJECT_STATUS.md) for the current execution state, authorization boundaries,
frozen identities, and operational blockers. The accepted three-process S1 primary raw
measurement is published in [M8_S1_MEASUREMENT_RAW.md](m8/M8_S1_MEASUREMENT_RAW.md), and its
separate [scientific interpretation](m8/M8_S1_INTERPRETATION.md) is complete. It records the
positive descriptive Car direction and severe Pedestrian transfer failure without causal or
winner claims. The supporting external-runtime ledger is maintained in
[M8_S1_EXTERNAL_RUNTIME_STATUS.md](m8/M8_S1_EXTERNAL_RUNTIME_STATUS.md).
The separate [zero-intensity raw measurement](m8/M8_S1_ZERO_INTENSITY_RAW.md) completed three
accepted processes and 2,568 calls. Its
[scientific interpretation](m8/M8_S1_ZERO_INTENSITY_INTERPRETATION.md) found no Pedestrian recovery
and persistence of the positive H5-over-H10 Car direction, without an intensity-causality claim.
The prospective [S2 scientific protocol](m8/M8_S2_PROTOCOL.md) and S1-derived paired partitions
are frozen. Its [CPU-only input freeze](m8/M8_S2_INPUT_FREEZE.md) records the complete ledger,
exact 1,712/1,712 M7 XYZT identity proof, and fresh-adapter replay. The October repeatability campaign
accepted 280 calls. Full-corpus execution remains pending. The
[Colab T4 handoff](PROJECT_STATUS.md#colab-t4-restore-and-zero-forward-readiness)
covers verified native restoration and readiness. The [T4 sizing aggregate](m8/M8_S2_COLAB_SIZING.md)
accepted 36 engineering forwards. The [December T4 repeatability attempt](m8/M8_S2_COLAB_REPEATABILITY_ATTEMPT_1.md)
stopped during process 08 after seven complete processes. The separate
[December 19 campaign](m8/M8_S2_COLAB_REPEATABILITY_ATTEMPT_2.md) accepted all 280
calls on a fresh worker. No previous calls were reused. Choose a sufficiently long
worker or review and validate the [prospective portability design](m8/M8_S2_DISPOSABLE_WORKERS_PROPOSAL_V1.md)
before planning full passes.
Under v2, qualify that worker, bind its policy, verify readiness and separately authorize
ten fresh passes there. Full-corpus work requires an accepted review on the same
runtime, owner attestation and a distinct grant.

## Future directions

The next M8 runtime must qualify and bind under the frozen S2 gates. Full-corpus inference
requires separate owner authorization. Other future work includes segmentation-model integration, broader
learned representations, camera fusion, physical-sensor validation, deployment optimization on
specifically available hardware, and productionization. Each requires explicit
scope, evidence gates, and applicable hardware/runtime authorization.

## Research backlog

The [five adaptive history hypotheses](m8/ADAPTIVE_HISTORY_RESEARCH.md) specify
matched-budget experiments for sweep completeness, occupancy, visibility and
motion, cross-sensor regional selection and detector-independent preprocessing.
Keep them separate from M8 replication. No new experiments are authorized.

**Hypothesis — fixed-budget, region-adaptive sweep selection.** At a fixed historical-point budget
per frame, a causal policy could allocate more older sweeps to sparse, motion-consistent regions
and favor recent sweeps in fast-moving or poorly aligned regions. This is a separate experiment
outside frozen S2.

Closest prior work includes [VADet](https://arxiv.org/abs/2411.13186), which varies history per
object by observed properties, and [MSF](https://arxiv.org/abs/2303.08316), which pools past points
in motion-propagated proposal regions. Compare against recent-only, uniformly spaced, and seeded
random sweep selection with identical historical-point caps, history span, detector, and target
points. Tune on development sequences and lock the policy before evaluation on held-out sequences.
Report per-class and range/motion-stratified detection metrics, point-budget utilization, and
latency including selection. Avoid ground-truth access during selection.

**Exploratory hypothesis for cross-sensor budgeting.** Occupied pillars may help predict
compute cost beyond raw point count. In the verified sizing inputs, B2 frames 322 and 69
have 1,340,512 and 1,339,216 points respectively, yet their CPU candidate pillar counts
are 14,163 and 32,774. Their paired mean T4 call times were 434.39 and 501.86 ms.
In the [descriptive sizing analysis](m8/M8_S2_COLAB_SIZING.md#occupancy-hypothesis),
adding candidate pillar counts improved held-out-frame latency estimates, with little
change in peak allocation error. The [supplementary controls](m8/M8_S2_OCCUPANCY_CONTROLS.md)
show lower joint latency error than points alone even after excluding B2 and combining
matched geometry. The nine selected frames cannot establish transfer across sequences
or sensors.

Outside frozen S2, validate point-only, pillar-only and joint predictors of synchronized
latency and peak allocated memory. Group repeated arms and observations by source frame,
hold out sequences and sensors, and charge the selection policy for estimating occupancy.
Compare detection quality at matched measured compute budgets before adopting a new cap.
