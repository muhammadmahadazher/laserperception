# Project status

This page is the canonical current-status summary. Historical protocols and results retain the
status recorded when they were created; this page does not rewrite them.

## Latest public release

LaserPerception v0.4.0 is the current release. It includes the lightweight CPU perception platform,
eight reviewed data adapters, guarded detector planning APIs, deterministic CPU multi-object
tracking, immutable semantic point results and evaluation, provider-neutral worker tooling, and the
historical PointPillars/TensorRT/ROS stack.

## Implemented capabilities

| Area | Current state |
|---|---|
| PointPillars | Official pretrained nuScenes model integrated; historical M1–M7 evidence frozen |
| TensorRT and ROS 2 | Historical deployment path released with explicit parity and rate boundaries |
| Perception platform | Model manifests, registry, validation, exact input contracts, deterministic dry-run planning |
| Tracking | Deterministic class-aware constant-XY-velocity tracking over timed `DetectionFrame` input |
| Semantic results | Immutable row-aligned results, taxonomy descriptions, identity-bound serialization, confusion/IoU evaluation |
| Data adapters | Eight reviewed input paths with CPU-safe discovery and local inspection |
| External workers | Verified artifacts, task manifests, qualification records, persistence helpers, fail-closed authorization boundaries |

Tracking has no claimed end-to-end detector/tracker benchmark. Semantic infrastructure does not
include a production segmentation model.

## Historical frozen milestones

M1–M7 are historical and frozen as applicable. Their accepted, failed, rejected, and diagnostic
records remain authoritative for their exact commits and environments. M6c closed with the
accepted projected-reference R3 result while retaining the original R2 failure. M7 completed the
controlled-history study and retains its preflight failures.

## Active M8 research

M8 selected the official pretrained DSVT-Pillar + TransFusion candidate. P1 engineering and the
frozen S1 protocol are complete. External A40 qualification and the fresh ten-process, 140-call
Stage R campaign are preserved. A later accepted primary campaign completed three fresh processes,
856 A2/E2 conditions per process, and 2,568 accepted canonical calls at frozen execution commit
`6994d72c3e7691a86116d1417ac3ae08256d163f` and receipt file SHA256
`bef4c55575581aefe8f477e32d1b394f40823a0b0858c66c3ac5c1fae141ec4d`.

The M8 primary A2/E2 [raw measurement](m8/M8_S1_MEASUREMENT_RAW.md), compact primary and secondary
results, and measurement manifest are published. Its separate
[scientific interpretation](m8/M8_S1_INTERPRETATION.md) records exact threshold-level agreement
across all three processes. Car recall was 19/66 for A2/H10 and 43/66 for E2/H5, satisfying the
prospective positive-direction criterion. Pedestrian recall was 0/396 and 1/396, a severe
class-specific cross-domain failure. This is a frozen detector-stack comparison: winner selection,
architecture or intensity causality, statistical significance, and production readiness are not
claimed.

The separately authorized zero-intensity intervention completed three accepted fresh A40
processes and 2,568 canonical calls at execution commit
`95fb66ac1f57c41f06f05bd9ef5dac27b1e3ea54`. Its
[raw measurement](m8/M8_S1_ZERO_INTENSITY_RAW.md) and separate
[scientific interpretation](m8/M8_S1_ZERO_INTENSITY_INTERPRETATION.md) are published. The
intervention did not rescue severe Pedestrian failure (H10 0/396 to 0/396; H5 1/396 to 0/396),
while the positive H5-over-H10 Car direction persisted (+24/66 primary; +26/66 zero intensity).
H10 Car changed from 19/66 to 17/66, with its two-TP difference at 0–20 m; H5 Car stayed 43/66.
The intervention supplies no affirmative evidence that raw intensity mismatch alone is sufficient
to explain Pedestrian failure, but all-zero intensity may also be out of distribution, so that
hypothesis is not ruled out. Retaining the original raw values is not necessary for the observed
positive Car direction. Intensity causality or a unique mechanism is not established. Primary and
zero-intensity processes
are separate realizations and are not paired. The prospective
[S2 scientific protocol](m8/M8_S2_PROTOCOL.md), minimum-gap/denominator-stability rule,
normalized-recovery eligibility, multi-realization partition rule, and S1-derived V2 paired
partitions are frozen. The CPU-only input implementation and ledger, 1,712/1,712 M7 XYZT identity
proof, and implementation review are recorded in the
[S2 CPU-only input freeze](m8/M8_S2_INPUT_FREEZE.md). External runtime binding and separate
inference authorization remain pending for any future active worker. The CPU-only
[S2 execution-path handoff](m8/M8_S2_RUNTIME_HANDOFF.md) freezes authorization, atomic attempt,
qualification, sizing-plan, and deterministic aggregation software for a future external runtime;
it made zero detector calls. The [first S2 external qualification attempt](m8/M8_S2_QUALIFICATION_ATTEMPT_1.md)
passed the 1,712-record input gate but stopped before runtime-policy capture: the generated
upstream version file was rejected and CUDA 11.8 development headers were incomplete. The
prospective compatibility repair requires exact generated bytes and a complete development
pre-build gate. [Qualification attempt 2](m8/M8_S2_QUALIFICATION_ATTEMPT_2.md) subsequently
accepted 28/28 frozen inputs and both 7/7 same-runtime CUDA coordinate identities on an A40;
its evidence is preserved and the temporary Pod was deleted. This historical policy is not
portable and no active runtime exists. The [GT-blind sizing execution freeze](m8/M8_S2_SIZING_EXECUTION.md)
defines a separate sizing-only scope for two processes and 36 engineering calls.

The [first S2 sizing attempt](m8/M8_S2_SIZING_ATTEMPT_1.md) passed fresh structural qualification
but failed full model initialization because torchvision was absent, with zero engineering or
scientific calls; its A40 Pod was deleted. The prospective
[candidate-readiness gate](m8/M8_S2_CANDIDATE_READINESS.md) requires exact package metadata and
zero-forward full initialization before fresh sizing/repeatability/full-pass authorization.
On October 4, 2026, the S2 repeatability campaign's machine review accepted 280 scientific calls
across ten complete processes of 28 sentinel conditions each. The full corpus remains pending
and requires separate owner authorization. The underlying receipts and raw evidence are preserved
privately. A future runtime requires its own binding, qualification, and scope-specific
authorization. Training has not started.

The earlier 779-condition primary attempt remains `INCOMPLETE`, with zero accepted complete
processes and zero accepted canonical calls. A separate interrupted 26-condition attempt before the
accepted pass-1 restart is also preserved externally with zero accepted canonical calls. Neither
partial attempt was spliced into the accepted campaign.

Historical incomplete-attempt accounting remains explicit:

- accepted complete primary processes: 0
- accepted canonical primary calls: 0
- pass 2 started: false
- pass 3 started: false

## External GPU operational status

External GPU tooling is provider-neutral. RunPod has been used operationally for M8 qualification
and Stage R. Several bounded A40/A6000 allocation attempts on 2026-09-22 failed before Pod creation
and produced zero detector calls or new GPU spend. The December 8 Colab T4 setup probe captured
stock toolchain and hardware information, passed a small stock-Torch CUDA operation, and verified
runtime teardown. It executed zero detector calls and granted no S2 authorization.

On December 10, a separate Colab T4 passed the frozen S2 development gate with Python 3.10.22,
CUDA 11.8.89, and GCC/G++ 11.4.0. All seven pinned DSVT extensions built and imported with
`sm_75` code. The assignment was removed and independently verified after 20 minutes 21 seconds.
That build preserved binary hashes and logs only.

On December 11, the pinned Torch 2.1.0+cu118 and TensorRT 8.6.1 imported in that order in the
same process in an isolated, driverless Linux CPU environment. The TensorRT wheels resolved
CUDA 12 cuBLAS through the Python environment while Torch retained its CUDA 11 libraries. The
CUDA 11.8 compiler prefix stays separate. The import check used zero Colab compute units.

A separate December 11 T4 qualification attempt verified the staged inputs, passed the CUDA
development and Torch–TensorRT import gates, and built and imported all seven `sm_75` extensions.
Native bundle packaging stopped when `nvidia-smi` exited 12 while loading NVML. The assignment
was released after 21 minutes 54 seconds, with a separate session listing confirming removal.
The worker stopped before producing an input-gate receipt.

On December 13, a fresh T4 passed the isolated NVML checks, CUDA development gate and
Torch–TensorRT import. All seven extensions built and imported with verified `sm_75` code.
The controller verified the bundle and its members on the workstation before acknowledging
the assignment and bundle digest. Private Drive readback confirmed the bundle and ABI manifest.

The frozen input gate accepted 1,712 conditions. Runtime binding stopped because the shallow
checkout lacked the required protocol freeze commit `5061d5d`. No runtime policy was issued.
A separate session listing 26 minutes and 1.5 seconds after allocation confirmed
removal. The account balance decreased by 0.51 CU.

A corrected archive includes all three required historical commits. On Linux CPU, the reviewed
source guard and static candidate checks passed with the recovered files in place.

### Colab T4 restore and zero-forward readiness

A second December 13 assignment ran the reviewed execution commit
`e9df1b72657d11f7f1bb14720421f1a9ad56b05a` with the corrected checkout. The worker restored
and imported all seven native extensions in 19.8 seconds with zero recompilations. Upload took
184.8 seconds and isolated environment preparation took 301.0 seconds, including package
downloads, development checks and Torch–TensorRT imports. These are single-session observations.

| Reviewed stage | Measured result |
| --- | --- |
| Input gate | 1,712/1,712 frozen conditions |
| Runtime binding | Fresh policy with matching worker, package and native identities |
| Structural qualification | 28/28 exact XYZIT inputs, 7/7 B2–A2 and 7/7 D2–C2 CUDA coordinate identities |
| Candidate readiness | Frozen DSVT-Pillar with TransFusion checkpoint loaded on `cuda:0`, eval mode and synchronization verified |

The run loaded neither ground truth nor an evaluator. It made zero detector forwards and zero
engineering or scientific calls. It establishes initialization on this T4. Inference memory,
performance and full-corpus results remain unmeasured here. Independent teardown verification
completed after 708.84 seconds. The balance fell from 198.72 CU to 198.60 CU, then 198.48 CU on
follow-up. These are account readings without an itemized charge.

### Reproducing the restore on another authorized worker

1. Check the corrected archive and every transfer chunk against the private manifest. Verify
   the reviewed HEAD and the protocol freeze, P1-E implementation and merge Git objects
   offline. Run the source guard and static candidate checks with the pinned assets.
2. Bind a fresh qualification-only grant to the worker. Match the sole T4 identity in the
   provider and isolated environments. Scope provider loader paths to `nvidia-smi`. Verify
   CUDA 11.8 development support and import Torch before TensorRT with its separate runtime
   libraries.
3. Verify the bundle against its external SHA-256 before extraction. Require the exact member
   inventory, dependency lock, generated version, Python and Torch ABIs, glibc, compiler,
   toolkit, ELF dependencies, symbol versions and `sm_75` code. Check all seven hashes and
   fresh import paths. Stop on a mismatch. Acknowledge the verified digest for this assignment
   and session only after confirming the durable off-worker copy.
4. Use isolated Python and the reviewed `scripts/detection/run_m8_s2.py` modes in this order.
   `input-gate`, `runtime-binding`, `qualification`, `candidate-readiness`. Verify each
   receipt and link it to the next stage under the [readiness contract](m8/M8_S2_CANDIDATE_READINESS.md).
   Archive receipts off-worker and verify removal independently.

### Colab T4 engineering sizing accepted

On December 13 the [first Colab sizing attempt](m8/M8_S2_COLAB_SIZING_ATTEMPT_1.md)
verified all 18 planned inputs per process on CPU. Staging failed before worker launch.
The [second attempt](m8/M8_S2_COLAB_SIZING_ATTEMPT_2.md) repeated the offline checks.
One file recovered on retransmission, but a second file timed out twice. Independent
session listings confirmed removal of both workers after their respective attempts.
Neither reached native restoration, a sizing grant or a detector forward.

The [December 13 recovery campaign](m8/M8_S2_COLAB_SIZING.md) released a third worker
after two fragments timed out. The next T4 verified all 99 files over Colab SSH, restored
seven extensions without compilation, passed the fresh structural and zero-forward readiness
gates, then completed two independent sizing processes under a distinct grant. The official
aggregate accepted four warmups and 32 measured engineering calls. Median synchronized
latency was 391.75 ms and peak Torch allocation was 2,818.41 MiB. Both campaign assignments
were independently verified absent.

`S2_RUNTIME_SIZED=true` applies to this measured runtime. The campaign made zero scientific
calls. `S2_REPEATABILITY_AUTHORIZED=false` and `S2_FULL_CORPUS_AUTHORIZED=false`.
These flags describe the sizing campaign only.

### December 14 T4 scientific repeatability incomplete

The [December 14 T4 attempt](m8/M8_S2_COLAB_REPEATABILITY_ATTEMPT_1.md) passed fresh
qualification and zero-forward readiness. Under a separate grant, seven sealed processes
completed 196 calls. Contact was lost during process 08 and its count is unknown
(196–224 scientific calls total). Independent listings confirmed backend removal.

The seven records agreed on 336/336 available comparisons. The aggregator rejected
the incomplete set. No ten-process review, owner attestation or full authorization exists
for this attempt. The October result remains historical.

### December 19 T4 scientific repeatability accepted

The [fresh repeatability campaign](m8/M8_S2_COLAB_REPEATABILITY_ATTEMPT_2.md)
stopped one T4 before science after a dependency retrieval failure. A second T4
restored all seven extensions without compilation, passed fresh qualification and
zero-forward readiness, then completed ten independent processes. All 280 calls
matched their incremental copies. The reviewed v2 aggregator accepted 504/504
discrete comparisons and offline verification reproduced the review. These
repetitions cover seven selected frames. They do not establish corpus performance.

Both assignments were independently verified absent. No owner attestation or
full-corpus authorization was issued. Under v2 another worker requires its own
qualification, readiness, grants and ten repeatability processes before owner
review. The [disposable-worker proposal](m8/M8_S2_DISPOSABLE_WORKERS_PROPOSAL_V1.md)
is pending review. Full-corpus execution and training remain pending.

## Independent external evaluation

OmniLink independently evaluated historical v0.3.0 using synthetic OmniSim scenes. Transform and
reconstruction checks passed, while neither sparse nor native authored traffic-cone input produced
a valid intended match at score threshold 0.25. This is a negative domain-gap observation, not a
dataset-level benchmark. See [the detailed record](external/OMNILINK_OMNISIM_EVALUATION.md).

## Pending and future work

- Qualify and bind a future external S2 runtime, including same-runtime CUDA structural preflight,
  before seeking separate full-corpus authorization. The CPU-only input ledger and exact
  1,712-condition M7 XYZT identity proof remain frozen.
- Production segmentation, camera fusion, broader learned representations, physical-sensor
  validation, and productionization remain future work.

See [ROADMAP.md](ROADMAP.md) for milestone order, [BENCHMARKS.md](BENCHMARKS.md) for evidence, and
[FAILURE_INDEX.md](FAILURE_INDEX.md) for preserved failures.
