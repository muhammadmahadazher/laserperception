# Changelog

All notable changes to LaserPerception are documented here. The project follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and semantic versioning.

## [Unreleased]

### Research / M8 measurement

- Record the December 19 T4 repeatability machine review, 280 accepted calls,
  504 exact discrete comparisons and independent recovery audit. Separate the
  sentinel diagnostics, proposed worker protocol and research backlog from the
  frozen scientific implementation.

- Document the incomplete December T4 repeatability attempt, seven verified processes,
  uncertain eighth process, teardown and worker-specific review requirements. Add separate
  exploratory latency controls using only existing sizing data.

- Record the third Colab staging failure and the subsequent accepted T4 engineering sizing
  result. Two fresh processes completed four warmups and 32 measured forwards. Preserve
  the separate historical repeatability result and the pending full corpus.

- Record the second Colab sizing transfer failure, the affected input and retry timings,
  verified teardown and the remaining staging gate. No detector calls ran.

- Document verified CPU coverage of all planned S2 sizing inputs and the first Colab
  sizing transfer failure. The worker was released before detector execution.

- Record the subsequent T4 restore of seven native extensions without recompilation, accepted
  S2 structural qualification and synchronized zero-forward candidate readiness.

- Record the December 13 T4 native bundle recovery and accepted S2 input gate. Missing Git
  history blocked runtime binding. The corrected archive passed CPU static checks.

- Record the verified S2 native extension build on a Colab T4 and the pinned Torch and TensorRT
  import check in an isolated Linux CPU environment.

- Record the December 11 T4 qualification attempt. All seven extensions built and imported.
  An NVML loader error during bundle packaging stopped the worker before qualification.

- Require prospective S2 full candidate initialization with a zero-forward readiness receipt
  before sizing/repeatability/full authorization. Pin torchvision and the audited eager import
  dependencies; preserve the historical zero-call sizing failure. No GPU or science executed.

- Record the accepted historical S2 qualification on a now-deleted A40 and freeze a separate
  GT-blind sizing-only execution/authorization path for two fresh processes and 36 engineering
  calls, with prediction discard, atomic accounting and existing cost projections. This CPU-only
  change executes no sizing or scientific calls and changes no frozen plan or scientific inputs.

- Repair S2 external qualification compatibility: narrowly verify the pinned DSVT-generated
  version file, add a CPU-testable CUDA 11.8 development pre-build gate, and preserve the first
  blocked qualification attempt. Frozen inputs/science are unchanged; no S2 detector calls occurred.

- Freeze the CPU-only M8 P1-S2 scientific execution path, scoped authorization and runtime-policy
  checks, streamed input gate, atomic attempts, same-runtime CUDA preflight contract, fixed GT-blind
  sizing plan, and deterministic repeatability/full aggregation. No runtime was bound, owner
  inference authorization issued, or S2 detector call made.
- Freeze the CPU-only M8 P1-S2 B2/C2/D2/F2 input implementation and 1,712-condition ledger with
  exact M7 XYZT identity and a 28-condition fresh-adapter replay. Runtime binding and detector
  inference remain separately gated; no S2 detector calls occurred.
- Freeze the prospective M8 P1-S2 scientific protocol and S1-derived paired partitions: Car
  shared/E2-only/A2-only/neither/unstable counts are 19/24/0/23/0, and the three exact Car gaps
  are 24. This protocol predates and governs the separate input freeze; runtime binding and
  inference authorization remain pending.
- Interpret the frozen three-process M8 S1 zero-intensity measurement separately from the primary:
  Pedestrian failure persisted, H5-over-H10 Car direction remained positive, and the two-TP H10
  Car reduction was confined to 0–20 m at the frozen operating point. Primary and zero-intensity
  processes are not paired; no intensity-causality or significance claim is made. S2 design may
  begin, while execution remains blocked and unstarted.
- Publish the three-process, 2,568-call M8 S1 zero-intensity raw measurement with verified
  per-condition source/transformed input provenance, deterministic CPU aggregation, separate
  primary-versus-zero-intensity distributions, and no causal or significance claim. S2 and training
  remain unstarted.
- Preserve original and transformed input SHA256 identities plus the exact intervention descriptor
  in zero-intensity condition evidence, with fail-closed validation. This prospective
  evidence correction does not change the frozen intervention or accepted primary measurement.
- Add the evidence-bound M8 P1-S1 scientific interpretation. It records exact three-process
  threshold-level agreement, a positive descriptive A2/H10-to-E2/H5 Car direction, the severe
  Pedestrian cross-domain failure, annotation-conditioned AP limits, and frozen-stack comparison
  boundaries.
- Recommend the preregistered zero-intensity intervention for separate owner authorization without
  asserting intensity causality. Keep S2 blocked on prospective denominator-stability,
  multi-realization partition, identity, validation, runtime, and authorization rules.
- Publish the frozen three-process M8 S1 primary A2/E2 raw measurement with 2,568 accepted
  canonical calls, compact primary and secondary characterizations, exact evidence bindings, and
  deterministic CPU-only reducers.
- Preserve the earlier incomplete 779-condition attempt and interrupted 26-condition attempt as
  zero-accepted-call evidence. S2 and training remain unexecuted.

## [0.4.0] - 2026-09-22

### Added

- Add P0 immutable model/input manifests, CPU model registry and validation, deterministic planning,
  and model CLI discovery.
- Add P1 guarded PointPillars/DSVT backends, authorization-first execution boundaries, typed
  prediction pipelines, and CPU-safe dry-run support.
- Add CPU tracking P2: deterministic class-aware constant-velocity tracking over explicitly timed precomputed
  `DetectionFrame` values, with lifecycle, serialization, CLI, example, and CPU regressions.
- Add P3 immutable row-aligned semantic results, taxonomy/coordinate descriptions, identity-bound
  sidecars, confusion/IoU evaluation, CLI, examples, and CPU regressions.
- Add P4 metadata-first discovery and local inspection for eight reviewed data-adapter paths.
- Add provider-neutral worker manifests, verified artifact transfer, persistence, qualification
  records, and fail-closed authorization boundaries.

### Changed

- Adopt local CPU-first development with separately selected external GPU workers and Drive-backed
  non-Git persistence.
- Keep the core wheel lightweight while expanding public CPU APIs for data, planning, tracking,
  semantic evaluation, and worker tooling.
- Preserve the frozen historical PointPillars/TensorRT/ROS stack and model IDs while updating active
  package, ROS, citation, security, and release metadata to v0.4.0.

### Research / M8 engineering

- Add guarded M8 external-runtime readiness and exact frozen artifact/input inventory.
- Add an execution-bound complete CPU input-gate receipt, Stage R consumed-input verification,
  bounded four-worker live primary revalidation, and frame-major 428-pair primary inference.
- Preserve fail-closed `INCOMPLETE` attempt evidence before frozen-source loading, gate completion,
  and backend construction.
- Record the external A40 Stage R chronology, the incomplete 779-condition primary attempt with zero
  accepted canonical calls, and capacity-blocked follow-up allocations without claiming a primary
  scientific result.

### Documentation / evidence

- Add a canonical current-status page, present-day README, architecture, FAQ, roadmap, vision,
  failure index, and M8 external-runtime status record.
- Document the independent OmniLink/OmniSim v0.3.0 evaluation, including exact transform/input
  verification and the negative traffic-cone domain-gap result, without redistributing raw assets.
- Add sanitized machine-readable M8 operational diagnostics and external-evaluation evidence with
  focused schema/claim-boundary regressions.

### Known limitations

- M8 primary A2/E2 remains pending; the incomplete 779-condition attempt contributes zero accepted
  canonical calls. Zero-intensity, S2, and training have not run.
- Semantic APIs provide result/evaluation infrastructure without a production segmentation model.
- Tracking operates on precomputed detections; no end-to-end detector/tracker benchmark is claimed.

## [0.3.0] - 2026-08-26

### Added

- Official KITTI Raw decoding, Raw-devkit pose/calibration handling, a frozen KITTI-to-model basis,
  deterministic offline multi-sweep reconstruction, and ROS replay/integration tooling.
- Frozen-detector cross-domain characterization across 428 current KITTI Raw frames and 856 paired
  H10/H5 conditions, with Raw-tracklet metrics, capacity diagnostics, and real visualizations.
- A complete M6 documentation index and technical note connecting the failed gates, diagnoses,
  prospective protocols, accepted evidence, and final claim boundaries.

### Changed

- Widened the M6 TensorRT structural input profile from the historical 30,000-voxel maximum to the
  upstream preprocessing contract's 40,000 maximum without changing the ONNX, model, precision,
  thresholds, voxel geometry, or postprocessing. This is not a latency or performance claim.
- Prepared Python, ROS, citation, changelog, roadmap, and release-facing metadata for v0.3.0.

### Validation / Evidence

- M6a prospective Protocol R2 passed 271/271 exact Raw-devkit pose comparisons, a separate 108/108
  canonical-drive transfer check, exact decoding, and 24/24 deterministic offline reconstructions.
- M6b completed all 856 frozen H10/H5 conditions. At score 0.25 and oriented BEV IoU 0.50, H10
  Car/Pedestrian recall was 0.242/0.553 and H5 was 0.727/0.677. This is a compound history ablation;
  temporal span alone was not isolated as the cause.
- M6c final R3 validation passed 24/24 Gate 1A, 856/856 Gate 1B, and 860/860 unique projected live
  conditions byte-for-byte. The detector envelope retained 113/113 detections, 81/81
  high-confidence coverage, 81/81 passes for every continuous metric, zero class mismatches, zero
  continuous outliers, and 10/10 exact `Detection3DArray` conversions.

### Preserved failures / limitations

- The initial M6a odometry-equality gate remains FAIL; R1 diagnosed distinct official timing/data
  products before prospective R2 was frozen. The original M6b run remains a structural stop because
  the 30k engine rejected valid input before network execution.
- M6c R2 remains failed at the original-M6a byte boundary. D1 identified the unit-quaternion/SO(3)
  representation boundary, and prospective R3 used same-platform projected references without
  weakening R2 or adopting a tolerance.
- The detector remains the unchanged official pretrained nuScenes PointPillars checkpoint. No
  training or fine-tuning, official KITTI benchmark AP, physical-LiDAR validation, real-time ROS
  measurement, production-readiness claim, or safety certification was added.

## [0.2.0] - 2026-08-20

### Added

- Raw ROS 2 LiDAR ingestion for compatible scalar float32 XYZ `PointCloud2`, time-aware tf2 lookup
  through a fixed frame, bounded current-plus-ten-sweep history, and publication into the existing
  model-ready detector boundary.
- The ROS-independent M4.5a `MultiSweepBuilder`, nuScenes raw replay, launch/config installation,
  fail-closed input and TF handling, ROS-native regressions, and sanitized exactness evidence.

### Changed

- Corrected the ROS-to-`SweepTransform` inverse-translation adapter from `-t` to `-R.T @ t` while
  preserving the accepted accumulation core and every frozen detector/runtime artifact.
- Updated current Python, ROS, citation, quickstart, release-note, and repository metadata for the
  v0.2.0 release.

### Scientific chronology

- M4.5a matched 81/81 mini-val model-ready matrices byte-for-byte against the pinned official
  preparation path: two current-only scene starts and 79 ten-history samples. Its frozen 20-sample
  detector outputs also remained exact.
- The first M4.5b full-history W1 raw ROS run failed at 354,184 points versus 354,182 expected. The
  failed record remains preserved.
- A transform ledger localized the discrepancy to the ROS/tf2 adapter. A fail-first
  rotation-plus-translation regression exposed the incorrect `-t` storage rule.
- The minimal `-R.T @ t` repair restored exact scene-start, W1, and rotation-stratified sentinel
  reconstruction. Final validation passed 20/20 model-ready inputs, voxel tensors, raw TensorRT
  outputs, DetectionFrames, and Detection3DArray semantic/geometric content exactly. The older
  model-ready M3 smoke also passed.

### Scope

- M4.5/M4.5b was correctness and integration work, not a new performance campaign. Historical
  model-ready M3 10/15/20 Hz evidence is not a raw-ingestion throughput claim.
- No checkpoint, model, ONNX, engine, exact-fast implementation, threshold, class mapping, voxel
  geometry, or historical M1/M2/M3/M4.5 evidence changed.

## [0.1.0] - 2026-08-13

### Added

- A lightweight Python 3.10–3.13 core with point-cloud I/O, explicit transforms, dataset adapters,
  ontology/audit tooling, and framework-independent `Detection3D`/`DetectionFrame` contracts.
- Official pretrained MMDetection3D PointPillars inference on nuScenes v1.0-mini, original BEV
  rendering, and a sanitized RTX 4060 Laptop FP32 measurement (M1).
- Pinned MMDeploy ONNX and TensorRT FP16 deployment, parity/fidelity tools, external artifact-hash
  validation, and a repaired native-PyTorch-versus-TensorRT benchmark (M2).
- A ROS 2 Humble package with a strict model-ready multi-sweep `PointCloud2` contract,
  `Detection3DArray` output, bounded QoS, replay, RViz/Foxglove markers, and ROS-native tests (M3).
- The supported LaserPerception `exact_fast` deterministic voxelizer and explicit `official` /
  `exact_fast` plus `full` / `live` policies.
- Reproducibility records, release quickstart, validated demo wrapper, release notes, and packaging
  metadata for v0.1.0.

### Scientific chronology

- M1 established real FP32 inference and a warm-cache, repeated scene-start benchmark. Later sweep
  auditing confirmed that its `mini_val` index 0 input has zero available history; the configured
  ten-sweep pipeline itself is intact.
- M2 parity v1 failed and remains failed. The separately preregistered parity v2 passed on the
  unchanged frozen engine.
- The first M2 benchmark at `e2f9b6b…` was rejected because MMDeploy-rewritten eager PyTorch was an
  invalid performance denominator. The retained diagnostic then proved native/rewrite fidelity;
  the repaired canonical benchmark used native MMDetection3D PyTorch FP32 and measured a 1.2991×
  end-to-end median TensorRT speedup on scene-start index 0.
- Sweep-history verification qualified M1/M2 scene-start performance separately from the 19
  full-history cases in the frozen 20-sample correctness suite.
- M3A preserved its failed scene-start 20 Hz stress result rather than presenting it as success.
- M3B-V1 rejected upstream `deterministic=False`: it changed saturated retained-point subsets and
  observable repeatability.
- M3B-V2 replaced that candidate with `exact_fast`, which matched all 81 validation voxel outputs
  bit-for-bit and retained exact frozen raw detector outputs and final detections.
- Final M3 production correctness passed, then representative W1 (10 historical sweeps plus current,
  354,182 points) sustained 10 Hz cleanly; 15 Hz and 20 Hz were not sustained.

### Changed

- The historical/evidence default remains official deterministic voxelization with full provenance.
  ROS deployment explicitly selects exact-fast voxelization with live provenance and fails closed.
- Release-facing metadata now describes 3D object detection, TensorRT deployment, deterministic
  voxelization, and ROS 2 rather than the parked semantic-segmentation research direction.

### Limitations

- nuScenes, the pretrained checkpoint, ONNX, TensorRT engine, GPU environment, and ROS 2 stack are
  external and are not included in the core wheel.
- v0.1.0 requires model-ready multi-sweep `PointCloud2`; it does not build sweep history from a raw
  physical LiDAR stream.
- Training, tracking, camera fusion, INT8, additional detectors, and Jetson measurements are not
  included. The project is not safety certified.
