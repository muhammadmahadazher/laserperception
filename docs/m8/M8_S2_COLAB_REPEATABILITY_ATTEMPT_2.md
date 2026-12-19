# M8 P1-S2 · December 19, 2026 T4 repeatability

**The v2 machine review accepted 280 scientific calls across ten fresh
processes. All 504 required discrete comparisons agreed.** Independent CPU
verification reproduced the review from the ten sealed attempts. No owner
attestation or full-corpus grant was issued. Both T4s were released.

The October campaign and the [incomplete December 14 attempt](M8_S2_COLAB_REPEATABILITY_ATTEMPT_1.md)
remain separate. No process or authorization from either entered this result.

## Execution and verification

The scientific runner and evaluator used commit
`e9df1b72657d11f7f1bb14720421f1a9ad56b05a` with DSVT
`8cfc2a6f23eed0b10aabcdc4768c60b184357061`.
Use the [runtime handoff](M8_S2_RUNTIME_HANDOFF.md) and frozen source for
reproduction. The private controller and observation tools ran outside the
scientific process. Each new worker requires fresh authority and receipts.

1. On CPU, verify the corrected 26-part input archive, native archive, Git
   history offline, source guard, checkpoint, configuration, 93 locked packages,
   reconstruction sources and separate GT pack. Reconstruct all 28 sentinel
   inputs and verify their identities before allocation.
2. Check account, backend sessions, cost and independent cleanup watchdog.
   Bind the sole GPU, host and assignment to a fresh qualification grant.
   Check provider and isolated NVIDIA-SMI and telemetry, CUDA development,
   Torch then TensorRT imports, native ABI, hashes and loaded extension paths.
3. Use the [reviewed runner](../../scripts/detection/run_m8_s2.py) for
   input-gate, runtime-binding, qualification and candidate-readiness in order.
   Verify the chain off-worker before issuing a readiness-bound repeatability-only
   grant and staging GT. Initialize a fresh detector per process. Run only the
   prescribed seven frames in B2, C2, D2, F2 order with frozen evaluation.
4. Verify each sealed attempt, process identity and cumulative claims against
   the incremental record. Acknowledge only after durable storage and byte
   readback. Feed only complete canonical attempts to the [reviewed aggregator](../../src/laserperception/evaluation/m8_s2_aggregation.py).

### Infrastructure and gates

The first T4 failed before science when six GCC 11 packages could not be
retrieved. It was independently verified absent after 425.58 s. The second
deployment included the same six hash-verified cached artifacts. No pins changed.

| Second worker | Measurement |
|---|---|
| Device | One Tesla T4, 15,360 MiB, SM 7.5, driver 580.82.07 |
| Compact SSH upload | 240,716,036 bytes, 41 files, 492.54 s |
| Isolated environment | 323.23 s including 20.94 s for 7/7 native restores, zero builds |
| Runtime | Python 3.10.22, Torch 2.1.0+cu118, TensorRT 8.6.1, CUDA 11.8 development |
| Inputs and policy | 1,712/1,712 in 1.12 s, fresh binding in 3.73 s |
| Structural qualification | 28/28 XYZIT, 7/7 B2–A2 and 7/7 D2–C2 CUDA coordinate identities in 86.49 s |
| Readiness | Frozen checkpoint, cuda:0, eval, synchronized, zero forwards in 16.11 s |

GT and evaluators remained unloaded through readiness. One early CLI download
of the environment summary failed. Backend presence was confirmed and the
summary was recovered. No launcher or scientific process was replayed.

## Recovery audit

A read-only observer followed the committed prefix of the atomic manifest.
It stored original condition bytes, manifest revisions and claims outside
the attempt. The workstation checked order, internal hashes, consumed inputs,
worker identity, process and grant bindings. It committed immutable batches
locally and mirrored each growing process archive to private Drive.

SSH carried the evidence stream and a heartbeat with separate child status.
CLI progress and backend listings provided independent checks. After a
communication failure, reconnect only for bounded reads of the exact verified
assignment. The controller limits recovery to 240 seconds and retains an
independent teardown watchdog. Unsealed prefixes remain forensic evidence.

CPU fixtures exercised disconnections after conditions 1, 14, 27 and 28,
including a simulated 161-second outage, collector restart, changed peers,
fallback, interrupted claims, corrupt, duplicate and out-of-order records,
storage and acknowledgment failure, replay prevention and watchdog cleanup.
A complete prefix without a terminal seal remained forensic only.

The live audit rechecked 296 batches, 280 original conditions and ten final
seals against the canonical attempts and the archived incremental copies.
There were 1,673 heartbeat observations and 282 mirror writes.

| Destination | Median delay | p95 delay | Maximum delay | Maximum backlog |
|---|---:|---:|---:|---:|
| Workstation | 0.53 s | 0.65 s | 0.87 s | 2 conditions |
| Drive mount readback | 0.89 s | 1.16 s | 1.44 s | 3 conditions |

Backlog counts observed conditions still awaiting receipt at each observation.
Both stayed within the four-condition target. Delays start at observer sampling,
use different machine clocks and include transfer and scheduling. They are
approximate. Drive mount readback does not measure server synchronization time.

## Official outcome and numerical stability

Processes 01–10 each attempted and completed 28 calls, with zero failed calls,
no extra warmups and no scientific retry. For each of nine later processes,
the aggregator compared each of 28 conditions and two classes with process 01.
The score cutoff was 0.25. It required exact prediction count, TP, FP, FN,
ignored count and matched GT identities at IoU 0.50, plus TP and identities at
0.30 and 0.70. No discrete mismatch occurred. Offline verification rehashed
42 controller files and reproduced the review with both `owner_reviewed` and
`full_corpus_authorized` false.

Machine review file SHA-256
`d02c4d6ecddac25a62a2a699b555ee8b443da9f13bf3e2e2be486b780f3e370e`.

Floating-point outputs varied. Across 28,530 prediction positions in 252
condition pairs, all list lengths agreed. Four low-score positions were
consistent with two adjacent exchanges below 0.039. Comparing by index there
can confound box movement with order. Across the 405 positions at or above
0.25 in either list there were zero threshold crossings and zero class changes.
Maximum absolute score change was 1.43e-6, center distance 7.63e-6 m and
yaw change 3.58e-7 rad. Maximum comparable matched-IoU change was 2.89e-7.
These are supplementary diagnostics. The frozen gate tests discrete agreement.

## Supplementary detection diagnostics

These are seven selected frames, with eight Car and six Pedestrian observations
per arm. Repeating them does not enlarge the independent sample. Counts come
from saved evaluator decisions in process 01. No predictions were generated
or reassigned for this analysis. Counts are TP / FP / FN / ignored. Precision
is undefined when no positive prediction was scored. F1 uses the count formula
2TP / (2TP + FP + FN).

| Class | Arm | BEV IoU | Counts | Precision | Recall | F1 | Matched observations |
|---|---|---|---|---:|---:|---:|---|
| Car | B2 | 0.30 and 0.50 | 1 / 1 / 7 / 0 | .500 | .125 | .200 | A |
| Car | C2 | 0.30 and 0.50 | 3 / 1 / 5 / 0 | .750 | .375 | .500 | A D E |
| Car | D2 | 0.30 and 0.50 | 3 / 1 / 5 / 0 | .750 | .375 | .500 | A D E |
| Car | F2 | 0.30 and 0.50 | 5 / 2 / 3 / 0 | .714 | .625 | .667 | A B C D E |
| Car | B2 | 0.70 | 0 / 2 / 8 / 0 | 0 | 0 | 0 | None |
| Car | C2, D2 each | 0.70 | 0 / 4 / 8 / 0 | 0 | 0 | 0 | None |
| Car | F2 | 0.70 | 0 / 7 / 8 / 0 | 0 | 0 | 0 | None |
| Pedestrian | B2, D2 each | All three | 0 / 0 / 6 / 0 | — | 0 | 0 | None |
| Pedestrian | C2 | All three | 0 / 2 / 6 / 0 | 0 | 0 | 0 | None |
| Pedestrian | F2 | All three | 0 / 1 / 6 / 0 | 0 | 0 | 0 | None |

A–E are stable aliases for frame–track observations. A and B occur in one
frame, C, D and E in a later frame. A/C and B/D each share a track. The
private diagnostic retains the exact keys. A separate read of the first
sealed process from December 14 gave the same count and identity pattern.
No historical records enter the new review.

**Car score evidence.** For B and C the best overlapping retained Car
in each arm had IoU above 0.50. The scores explain the difference in eligibility.

| Observation | B2 | C2 | D2 | F2 |
|---|---:|---:|---:|---:|
| B | .114 | .220 | .212 | .382 |
| C | .128 | .203 | .246 | .291 |
| D | .230 | .470 | .311 | .564 |
| E | .249 | .529 | .358 | .575 |

Only F2 cleared 0.25 for B and C. B2 also missed D and E at the score gate.
F2 had another false positive relative to C2 and D2. A possible explanation
is that retaining complete selected sweeps preserves useful geometry. Sweep
selection and temporal evidence vary together, so the underlying reason for
the score changes remains unproven.

**Geometry.** For diagnostics only, we converted the hash-verified annotated
poses into the prediction frame and computed oriented BEV overlap in the
annotation field of view. The 12 arm-specific primary Car pairs reproduced
the recorded IoUs within 1e-7. Their center offsets were 0.108–0.375 m and
heading-axis errors 0.08–1.74 degrees. Predicted lengths exceeded the labels
by 0.60–1.22 m and widths by 0.44–0.55 m. Intersection cannot exceed the
smaller footprint and union cannot be smaller than the larger one. The largest
area-ratio bound was about 0.671, excluding 0.70 even with perfect alignment
for these pairs. Actual overlaps were 0.563–0.671. Some below-cutoff boxes
had higher overlap, including the .128-score B2 box for C at IoU .758.

**Pedestrians.** Each target-bearing condition retained 53–69 in-view
Pedestrian predictions before the evaluation score cut. For 21 of 24
target–arm combinations, no retained in-view box of any class overlapped
the target. The remaining three involved the same observation under B2,
C2 and D2, with best overlaps about .237–.290 and scores .015–.024.
Neither relabeling nor lowering the score alone could recover a 0.30 match
from these boxes. The missing well-localized candidates could reflect
upstream proposal, localization or filtering failures. The saved outputs
cannot isolate their cause.

## Runtime and accounting

The successful T4 ran for 2,206.57 s through verified teardown. The ten
processes took 1,041.61 s in total (102.45–106.69 s each), or 3.72 s per
condition including initialization, data handling and evaluation. This is
process wall time. See [engineering sizing](M8_S2_COLAB_SIZING.md) for
synchronized detector latency. Checkpoint waits added 130.04 s, including
47.52 s of controller verification and acknowledgment work.

Across 849 available NVIDIA-SMI samples, mean GPU utilization was 10.21%
and maximum utilization was 99%. Device memory used averaged 5,463 MiB
with an observed maximum of 7,495 MiB out of 15,360 MiB. Sampling may miss
peaks and includes other device allocations. These values cannot replace
a Torch allocator measurement. Minimum free worker disk was 215.85 GiB.

Both T4s ran at 1.32 CU/h. Estimated consumption from elapsed time was
0.156 CU for the failed deployment and 0.809 CU for the successful worker,
0.965 CU combined. The displayed balance moved from 194.93 to 194.82,
then 194.11 at final teardown and 194.00 on follow-up. The observed
account-wide decrease was 0.93 CU. No settled itemized charge was available.
Independent backend checks confirmed both assignments absent, and the
follow-up found zero active sessions at 0.00 CU/h.

## Full-corpus planning

These estimates assume one future successful worker lifecycle like this one,
including repeatability, plus 532.32 MB of additional inputs at 0.489 MB/s
(18.15 min). Scale process time and checkpoint waits by the ratio of planned
conditions to 280. This deliberately retains repeated startup and checkpoint
overhead. Full passes could have different frame costs, storage behavior and
failure rates. Owner decision time, failed workers and pilot runs are excluded.

| Scenario | Process hours | Checkpoint hours | Total hours | CU at 1.32/h |
|---|---:|---:|---:|---:|
| One 1,712-condition pass and preparation | 1.77 | 0.22 | 2.91 | 3.84 |
| Three passes on one worker | 5.31 | 0.66 | 6.89 | 9.09 |
| Three on one worker with 25% contingency | — | — | 8.61 | 11.36 |
| Three separately prepared workers, proposed only | 5.31 | 0.66 | 8.72 | 11.51 |

For three passes, allow roughly 121 MB of sealed archives, 553 MB unpacked,
174 MB of incremental batches and additional space for sources, claims,
temporary files and transfer retries. Reuse verified immutable package caches
and compact archives. Test incremental transfer costs at 1,712 conditions on
CPU before scaling the growing Drive archives. Consider immutable chunks
with a cumulative hash index to avoid repeatedly rewriting long prefixes.
Retain the canonical seals, claim and receipt checks.

The released worker's review cannot authorize another machine. Under v2,
schedule one sufficiently long worker and prompt owner review after fresh
repeatability. Obtain a separate attestation and full-pass grant there.
If that window is impractical, review the [versioned portability proposal](M8_S2_DISPOSABLE_WORKERS_PROPOSAL_V1.md)
and validate it prospectively before any change. The [research hypotheses](ADAPTIVE_HISTORY_RESEARCH.md)
remain outside frozen replication.
