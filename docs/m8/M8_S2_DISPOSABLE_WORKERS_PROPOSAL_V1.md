# S2 disposable workers · proposal v1

**Prospective design for owner review only.** No change to the frozen protocol,
runtime checks or acceptance criteria. No authority to execute. No prior attempt
or previously accepted review would enter a new campaign under this proposal.

## Decision

Retain v2 for any near-term replication on a worker with adequate uninterrupted
time. Prototype the validation of Option B separately before relying on disposable
workers for independent full passes. The [December 14 interruption](M8_S2_COLAB_REPEATABILITY_ATTEMPT_1.md)
demonstrated the cost of losing a worker. Better evidence recovery preserves
diagnostics but cannot complete a scientific attempt after that loss.

## Option A · single worker under v2

1. Verify full input and GT coverage, artifact digests, disk, cost and expected
   runtime availability on CPU. Schedule the owner review window before allocating.
2. Restore, qualify, bind the live runtime, initialize with zero forwards, then
   obtain a separate repeatability grant. Complete ten fresh processes of 28 calls
   on that worker. Preserve every attempt, including failed ones.
3. Require the official accepted 504-comparison review. The owner separately
   reviews that exact file and signs off on the bound receipt chain. A distinct
   full-pass grant covers the specified passes and root. Release the worker if
   the owner cannot review promptly. No approval is inferred from the machine review.
4. Run three independent 1,712-condition processes on that same binding. Verify
   the sealed evidence off-worker after each and use the reviewed aggregation.
   Reserve time to archive, stop and verify backend removal.

The [runner](../../scripts/detection/run_m8_s2.py) checks the live policy and
[review and attestation bindings](../../src/laserperception/detection/m8_s2_runtime.py).
A new hostname or GPU UUID changes the policy digest. The qualification and
readiness chain also changes. A new worker cannot consume the old review under
v2. This option minimizes between-worker variation and setup overhead. Loss of
the binding can invalidate the remaining schedule.

## Option B · prospective independent-worker protocol

### Immutable campaign and machine identities

Before allocation, publish a versioned protocol and schema for review. Freeze a
common manifest and its digest, containing all of the following.

- Reviewed execution tree and aggregator version, scientific protocol, input
  freeze, full and compact ledgers, partitions, sentinels, expected ordered
  condition IDs, reconstruction sources, GT/calibration hashes and evaluator.
- DSVT revision, generated version bytes, config, checkpoint, feature order,
  source-row order, randomness policy, precision, TF32, cuDNN and allocator flags.
- Exact package and Python build locks, SOABI, glibc and libstdc++ symbol versions,
  Torch CUDA and C++ ABI, toolkit, compiler, runtime libraries, driver, extension
  build manifest, seven ELF hashes and target architecture. Verify the loaded
  paths and their actual bytes, imported versions, library resolution and device
  compatibility on every worker. Permit no implicit rebuild.
- A single approved GPU model, SM architecture, VRAM class and single-device
  visibility. Start with identical T4 variants and driver builds. Exclude other
  accelerators and mixed driver/software revisions.
- Three predefined slots, the reference selection rule, validation thresholds,
  maximum attempts, interruption treatment, budget and stopping rules.

Bind a fresh worker manifest to that digest and the actual endpoint, hostname,
GPU UUID, campaign and lease. Preserve the full policy digest alongside any
equivalence comparison. A schema must explicitly enumerate identity-only
differences such as host, UUID, absolute root, timestamps and authorization
IDs. Compare every other scientific field exactly. Reject unknown fields until
reviewed. Never edit the captured policy to make two hashes match.

### Qualification and prospective acceptance

1. Obtain fresh worker-specific qualification authority. Check NVML and imports,
   1,712 exact inputs, real policy binding, 28 exact XYZIT sentinels, both 7/7
   same-device CUDA coordinate identities and synchronized zero-forward readiness.
   Stop at the first failed gate.
2. On the first eligible worker, use a separate grant for ten fresh repeatability
   processes. Require official v2 acceptance within that worker. Freeze the first
   ordered process as the cross-worker reference before seeing another worker.
   Preserve all ten, the review and an explicit owner decision.
3. Initially require the same ten-process test and owner review on every new
   worker. In addition, compare all ten processes to the fixed reference
   (560 sentinel/arm/class pairs per subsequent worker). Require exact consumed
   hashes, prediction counts, TP, FP, FN, ignored counts and matched identities
   at score 0.25 and IoU 0.50. Require exact TP and matched sets at 0.30 and
   0.70. Any discrepancy blocks the campaign. Never average away a disagreement.
4. Reject non-finite values or any change to threshold disposition. For validation,
   propose a separate numerical guard on retained, in-region evaluated predictions
   above the score threshold. Require equal class populations and an unambiguous
   one-to-one class-wise geometry correspondence. Proposed maximum absolute
   deviations are 0.00001 score, 0.001 m per center or dimension component,
   0.001 rad wrapped yaw, 0.001 m/s per available velocity component and 0.0001
   matched IoU. Reject missing fields, ambiguous correspondence, a changed match,
   cutoff crossing or any excess. Archive below-threshold ordering changes.
   These are candidate limits requiring prospective validation and owner approval.
   They have no role in v2 adjudication.
5. Authorize one full slot per accepted worker under a separate owner decision
   binding common manifest, local grant, full original policy, receipts,
   within-worker review, reference and equivalence decision. Each slot gets a
   new child, process UUID, independent model initialization, root and immutable
   attempt ID. Never carry a live process or partial condition list across workers.

### Provenance and failure handling

Use an owner-controlled append-only slot ledger with an exclusive lease per slot.
Record intent before launch. Preserve the original claim history, attempts,
telemetry, condition bytes, manifests, controller events, acknowledgments and
receipt digests. Verify incremental copies independently against the canonical
seal. A lost connection permits bounded read-only recovery of the exact worker.
Only that worker can run the reviewed interrupted-claim path. Missing seals or
uncertain calls block acceptance. Count every attempted call or report bounds.

A new, separately reviewed aggregator must first verify each original local
chain and claim root, then the common identity and owner-approved worker mapping.
Require exactly three distinct complete authorized slots, 1,712 unique ordered
conditions per slot and 5,136 accepted calls. Reject duplicates, missing attempts,
mixed chains, broken digests or selection by outcome. Keep per-worker outcomes
visible. Preserve failures with zero canonical credit. Only an explicitly reviewed
replacement decision can authorize a new whole process after failure. Never splice
or silently substitute. Freeze primary endpoints and the existing treatment of
multi-realization variation.

### Validation before adoption

- CPU fixtures must reject altered locks, slots, claim roots, stale grants,
  duplicated processes, digests and chronology. Inject outages before and after
  sealing, delayed storage visibility and inconsistent backend listings.
- Under separate future authority, validate a reference plus at least two
  independent workers, and a held-out fourth worker after all rules are locked.
  Require all 40 processes, 1,120 calls, four local reviews and each of the three
  cross-worker comparisons to pass. Log sensitivity to order changes and drift.
- Before confirmatory use, obtain approval for a pilot comparing an uninterrupted
  same-worker control with independently hosted complete processes. Check
  endpoint agreement, missingness and worker effects prospectively, with
  predefined rejection margins. This is extra validation compute. Exclude the
  pilot from the confirmatory result. Re-review any change before collecting
  replacement validation data.
- Require separate owner approval of the amendment, implementation and tests,
  validation results, worker-specific decisions and eventual scientific grants.

## Cost and validity

Let S cover restoration, staging, qualification, ten repeatability processes
and teardown, and P cover one full process and archival. A costs approximately
S + 3P. B initially costs 3S + 3P plus separate validation. At a common hourly
rate, the premium is 2S times that rate. The [December 19 projection](M8_S2_COLAB_REPEATABILITY_ATTEMPT_2.md#full-corpus-planning)
estimates A at 6.89 h and 9.09 CU, or 8.61 h and 11.36 CU with contingency.
B would use roughly 2.91 h per worker and 8.72 h total (11.51 CU) plus
validation. Four repeatability-only validation sessions alone would add about
2.45 h or 3.24 CU at the observed rate, before the pilot and any failures.
B shortens each required uninterrupted interval and
limits replacement to one whole slot if authorized. It introduces a worker
effect confounded with process variation. Sentinel agreement alone cannot
establish full-corpus equivalence. Retain the single-worker design until
prospective tests, review and separate authorization support the change.
