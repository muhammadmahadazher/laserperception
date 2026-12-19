# Colab T4 scientific repeatability attempt, December 14, 2026

**Incomplete.** Seven sealed processes document 196 scientific detector calls.
Contact was lost during process 08. The reviewed aggregator rejected the seven
records with `S2 process count differs`. There is no v2 review, owner approval
or full-corpus authorization. The [October result](../PROJECT_STATUS.md) remains
historical and separate.

## Interruption and accounting

The last downloaded status reported `s2-repeatability-08` in progress. After over
90 seconds without a successful progress read, the controller reported
`worker unreachable`. Its cancellation and recovery attempt failed. No eighth
snapshot, interrupted seal or terminal worker log was recovered. The evidence
cannot distinguish a transport outage from worker loss or establish how far the
child progressed. The stop command exited 1. The backend listing, independent
recheck and follow-up all confirmed absence. There was no replacement allocation.

- Passes 01–07 each attempted, completed and sealed 28 calls, with zero failures.
  Off-worker replay checked 32 files, including all seven snapshots, process
  identities, consumed inputs and cumulative claims.
- Pass 08 may have made 0–28 calls. No acknowledgment allowed pass 09 to begin.
  Total scientific calls are bounded by **196–224**. There were no warmups,
  sizing calls or retries. Zero calls contribute to an accepted ten-process review.
- Before another separately authorized attempt, test mid-process connectivity
  loss on CPU. Preserve sanitized progress errors and incrementally copy original
  records through an independent durable channel. Only the original worker can
  seal an interrupted claim. Never splice partial evidence or continue this root.

## Agreement in the seven complete attempts

Comparing pass 01 with 02–07 using the frozen signature gives **336/336**
agreements (6 × 28 × 2 classes). The required ten-process total is 504.
At score ≥ 0.25 and IoU ≥ 0.50 the thresholded count, TP, FP, FN, ignored
count and matched identity set agreed. TP and matched sets also agreed at
IoUs 0.30 and 0.70. These are descriptive checks on the recovered subset.

All 168 paired detection-frame hashes differed. Among 19,020 paired prediction
positions, 18,187 scores and 18,961 boxes differed. Maximum absolute score
difference was 1.3412 × 10⁻⁶ (rounded up). Two adjacent low-score positions
(bus and pedestrian, scores below 0.039) exchanged order in pass 03 on drive
0091 frame 11 B2. Index differences there do not measure movement of an object.
Across 270 position pairs at or above 0.25, no class changed or score crossed
the cutoff. Maximum center separation there was 7.64 × 10⁻⁶ m (rounded up).
This diagnostic preserves the saved order and never reassigns matches.

### Seven-frame diagnostics only

One reference process, score ≥ 0.25. Counts use the recorded evaluation region.
TP columns correspond to IoU 0.30 / 0.50 / 0.70. Other metrics use 0.50.

| Arm | Class | Predictions | TP | FP | FN | Ignored | Matched identities at 0.30 and 0.50 |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| B2 | Car | 2 | 1 / 1 / 0 | 1 | 7 | 0 | A |
| C2 | Car | 4 | 3 / 3 / 0 | 1 | 5 | 0 | A, D, E |
| D2 | Car | 4 | 3 / 3 / 0 | 1 | 5 | 0 | A, D, E |
| F2 | Car | 7 | 5 / 5 / 0 | 2 | 3 | 0 | A, B, C, D, E |
| B2 | Pedestrian | 0 | 0 / 0 / 0 | 0 | 6 | 0 | None |
| C2 | Pedestrian | 2 | 0 / 0 / 0 | 2 | 6 | 0 | None |
| D2 | Pedestrian | 0 | 0 / 0 / 0 | 0 | 6 | 0 | None |
| F2 | Pedestrian | 1 | 0 / 0 / 0 | 1 | 6 | 0 | None |

A and B denote two tracks in the same frame. C and D denote those tracks in
a later frame, and E a third track there. The exact frame/track keys remain in
the private diagnostics. No matches remained at 0.70. Repeating seven frames
does not expand the sample or establish an arm ranking or corpus performance.

## Reproduction boundary

Use the reviewed [runner](../../scripts/detection/run_m8_s2.py) at
`e9df1b72657d11f7f1bb14720421f1a9ad56b05a`, the [S2 protocol](M8_S2_PROTOCOL.md)
and [readiness contract](M8_S2_CANDIDATE_READINESS.md). The October A40 review,
December 13 T4 engineering sizing and this worker are separate campaigns.

1. On CPU, verify the corrected checkout and historical Git objects, upstream source,
   config, weights, package lock, M6 sources, S2 ledger, sweep data, poses and timestamps.
   Replay the 28 ordered consumed-input checks for drive 0001 frames 10, 11, 15, 83
   and 0091 frames 10, 11, 12. Each yields B2, C2, D2 and F2. The smaller frozen
   archive covered all seven frames without the sizing supplement through 322.
   Separately check both camera/Velodyne calibration files and both tracklet XMLs
   with `verify_frozen_gt_assets` against frozen S1 provenance.
2. On one authorized 15,360 MiB Tesla T4 (SM 7.5, driver 580.82.07), verify the
   provider and isolated NVML views. Bind the qualification-only grant to the live
   identity and commit. Verify the SSH transfer, pinned development environment,
   Torch then TensorRT imports, restored hashes, ABI and actual module locations.
   All seven extensions loaded without recompilation.
3. Run `input-gate` (1,712 exact), `runtime-binding`, `qualification` (28/28 exact XYZIT,
   7/7 B2–A2 and 7/7 D2–C2 CUDA coordinate identities) and `candidate-readiness`
   (checkpoint loaded, synchronized, eval on `cuda:0`, zero forwards). Keep GT and
   evaluator out. Probe the scientific sampler in the isolated environment.
4. Verify the receipt chain off-worker. Only then bind a separate repeatability-only
   authorization to the live policy, campaign root, receipts, commit and ten pass IDs,
   and deliver the verified GT pack. Run one fresh process per ID in order.
   Preserve each sealed attempt with the evolving `.s2_pass_claims` before the next
   process. Check the digest, original attempt, consumed hashes, counts and accumulated
   claim chain. Require an assignment- and digest-bound acknowledgment after private
   Drive-backed readback. The private archive holds the process IDs, UUIDs, per-pass
   hashes, evidence and grants.

| Component | Identity |
| --- | --- |
| DSVT | `8cfc2a6f23eed0b10aabcdc4768c60b184357061` |
| Config | `b0832e03ad11d4e0b61f0fb07d977e687763caae472a4f87ed750bdc2d13be0f` |
| Checkpoint | `a675149d095eef8ddc0c137ae46eeac075ccc504c7608162c71e7adf318793fb` |
| Native archive | `346c4016b2d27c4b47ddb5e9ab4bd1833f6068c05a35426bc67c39f36dbe1df0` |
| Dependency lock | `a590bf312b8e1f4e9587605f12c0c344aae79a447dbe1b34404ee67cb9ec3fd7` |
| Stack | Python 3.10.22, NumPy 1.23.5, Torch 2.1.0+cu118, torchvision 0.16.0+cu118, CUDA 11.8, TensorRT 8.6.1, spconv 2.3.8, torch-scatter 2.1.2+pt21cu118 |

## Timing and telemetry

| Logical pass suffix | Process UUID prefix | Process wall (s) | Checkpoint wait (s) | Status |
| --- | --- | ---: | ---: | --- |
| 01 | d3bf268a | 103.429 | 11.412 | Complete |
| 02 | 2ad7d9bf | 106.183 | 15.617 | Complete |
| 03 | ec625e32 | 101.416 | 11.113 | Complete |
| 04 | f0c80495 | 105.199 | 12.013 | Complete |
| 05 | 01d2c343 | 104.427 | 11.112 | Complete |
| 06 | 8e5c2f0a | 99.667 | 14.116 | Complete |
| 07 | 0b7f016e | 104.916 | 15.917 | Complete |
| 08 | Unrecovered | Unknown | No acknowledgment | Last seen running |
| 09–10 | None | — | — | Never started |

Initial SSH transfer and verification took 277.080 s for 194,319,044 bytes
(40 files, 71 fragments, no retries). The separate GT pack was 109,999 bytes.
Environment setup took 310.130 s, native restoration 20.300 s, input gate 1.018 s,
binding 4.440 s, qualification 81.681 s and readiness 15.601 s. The worker waited
26.422 s for scientific authorization and staging. Across seven checkpoints,
91.300 s of worker wait included 38.849 s of controller persistence checks,
verification and acknowledgment after receipt retrieval.

The seven child processes took 725.237 s total, or 3.700 s per condition including
startup, verification, reconstruction, inference, evaluation and recording.
[Engineering sizing](M8_S2_COLAB_SIZING.md) took 373.999 s for 36 conditions
(10.389 s each), including warmups. Scientific `verified_inputs` reconstructs
seven frames for 28 conditions, while sizing reconstructs each condition separately.
Sharing reconstruction is consistent with the 2.81-fold difference in end-to-end
rates. Inputs, process sizes and GT work differ. These records cannot isolate the
saving or establish scientific detector-only latency.

The sampler returned 586 available readings and zero missing across the seven
complete processes. Device memory reached 7,495 MiB in each. Mean GPU utilization
was 9.91%, maximum 97%, temperature 36–52 °C and SM clocks 585–1,590 MHz.
Sampled device usage can miss peaks and includes other runtime allocations.
It is distinct from Torch allocation or reservation in sizing.

The controller measured 1,781.74 s through independent teardown, including
the interruption and failed recovery. At the observed 1.32 CU/h this estimates
0.653 CU. Account balance fell from 195.41 to 194.93 CU (−0.48 CU) and remained
there at follow-up. No settled itemized charge was available.

## Planning estimates only

Scale complete-process wall and checkpoint waits by requested calls / 196.
For the session scenario include this entire assignment (retaining the lost interval
as contingency), three more mean process/checkpoint pairs to budget ten complete
passes, and 759 s for additional input transfer. Exclude owner decision time.
Scaling repeats startup and fixed checkpoint work conservatively. A changed frame
mix, transfer instability or longer verification can exceed these estimates.

| Future scope | Process h / CU | Checkpoint h | One session h / CU | Session +25% h / CU | Archives / extracted MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 1,712 | 1.76 / 2.32 | 0.22 | 2.78 / 3.675 | 3.48 / 4.59 | 40 / 184 |
| 3 × 1,712 | 5.28 / 6.97 | 0.66 | 6.75 / 8.91 | 8.43 / 11.13 | 121 / 553 |

The seven snapshots totaled 4.61 MB compressed and 21.10 MB in attempt files.
The historical full KITTI source archive was hash-checked on CPU (532.32 MB,
877.72 MB unpacked, 108 and 340 scans). Budget 727 MB outbound including
the smaller staging set, with about 17 minutes total at this run's 0.701 MB/s,
plus separate locked package downloads (6.22 GB). Deduplicate overlapping
files only after verifying all hashes and the full temporal coverage.
Allow three temporary copies of the extra archive, extracted inputs and both
forms of evidence, about 2.7 GB for one or 3.15 GB for three beyond the restored
runtime. The environment installer separately checks for 18.65 GB of free scratch
space before fetching dependencies. Reserve at least 5 GB beyond restoration and
recheck before each pass.
The minimum sampled free space here was 215.95 GiB.

One process looks plausible by duration. Three processes exceed this attempt's
four-hour envelope and would need separate approval. The [Colab FAQ](https://research.google.com/colaboratory/faq.html)
describes a general ceiling of 12 hours subject to availability and usage.
Even a run shorter than that can disappear, as this attempt illustrates.
Do not depend on a single uninterrupted Colab session for all three without
a recovery and resource decision.

## Can another T4 consume a prior accepted review?

**No under v2.** This incomplete attempt has no review to transfer. Even a complete
review would be worker-specific. The [runner](../../scripts/detection/run_m8_s2.py) verifies the current
policy before detector work. The [runtime checks](../../src/laserperception/detection/m8_s2_runtime.py)
bind the machine review to the execution and aggregation commit, input receipt, policy,
qualification and readiness digests. The policy includes the hostname and GPU UUID.
A replacement worker changes this chain even with identical restored binaries.
The separate owner attestation must bind the actual review file digest and that same
chain. A full-pass grant must bind both documents, its logical passes and campaign root.
[Aggregation](../../src/laserperception/evaluation/m8_s2_aggregation.py) checks common
process bindings, original campaign and claim history. Copying old receipts, changing
paths or pooling passes from replacement workers cannot satisfy these requirements.

- **Current protocol.** Plan one sufficiently long worker session with the owner available.
  Before allocation, verify full frame and sweep coverage, source hashes, GT pack and
  storage. On the new worker restore and verify the bundle, qualify and check readiness
  under fresh authority. Obtain a separate repeatability grant and repeat all ten
  processes there. If accepted, the owner must review that exact result and issue a
  separate attestation and full-pass authorization before three complete processes.
  Archive sealed evidence and claims after each process. Release if review cannot happen
  promptly. This preserves the strongest identity checks but incurs setup and repeatability
  on every replacement and risks losing an uninterrupted campaign.
- **Prospective option only.** Before collecting new results, separately review and
  version a cross-worker equivalence protocol. Pin source, config, checkpoint, data,
  evaluator, compiler and package locks, CUDA, driver, loaded native hashes, GPU model,
  architecture, VRAM and determinism settings. Retain fresh UUID-specific grants, policy,
  structural checks and readiness. Predefine an independent cross-worker sentinel
  replication test and rejection rule, how the owner links both chains, and how to
  preserve distinct worker provenance through aggregation. Validate on held-out workers
  before considering reduced repetition. That costs additional validation runs and
  cannot retrospectively authorize this evidence. No such change is in effect.
