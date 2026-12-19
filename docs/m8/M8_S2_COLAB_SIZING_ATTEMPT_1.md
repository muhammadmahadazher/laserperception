# M8 P1-S2 Colab engineering sizing attempt

**December 13, 2026 · Incomplete · S2_RUNTIME_SIZED=false**

The first Colab sizing assignment ended during staging. The previous T4 had passed
[zero-forward readiness](../PROJECT_STATUS.md#colab-t4-restore-and-zero-forward-readiness)
and was released. Its receipts were historical. No sizing authorization was issued on the
new worker. This attempt is separate from the [earlier A40 failure](M8_S2_SIZING_ATTEMPT_1.md).

## CPU input verification

The reviewed execution commit was `e9df1b72657d11f7f1bb14720421f1a9ad56b05a`.
The [frozen plan](../../benchmarks/m8/preregistration/m8_s2_qualification_plan.json) selects
two warmups followed by 16 measured conditions per process. The warmups repeat the B2
condition at frame 322 and F2 at frame 302. All nine distinct frames come from KITTI drive
0091 on 2011-09-26.

The qualification archive ended at frame 12 on this drive. A separate GT-free supplement
added contiguous Velodyne scans, OXTS records and extended timestamps through frame 322.
An offline rehearsal reassembled the original archive and the supplement from hashed parts.
It verified the three historical Git objects, source, checkpoint, calibration, M6 ledger,
1,712-condition input gate and compact identities. The reviewed condition loader verified
all 18 positions in order against full XYZIT, M7 XYZT and selected-row hashes. Point counts
and independently recomputed CPU candidate pillar counts matched the plan. A missing frame
was rejected.

| Arm | Planned positions excluding warmups | Points per input | CPU candidate pillars |
| --- | ---: | ---: | ---: |
| B2 | 4 | 1,335,860–1,354,031 | 14,163–32,774 |
| C2 | 4 | 729,919–739,547 | 13,172–30,070 |
| D2 | 4 | 729,919–739,547 | 13,172–30,070 |
| F2 | 4 | 729,035–738,539 | 12,394–28,098 |

These are input characteristics. The CPU rehearsal did not run a detector.

## Live outcome

The fresh worker exposed one Tesla T4 with 15,360 MiB, capability 7.5 and driver 580.82.07.
The controller bound a fresh qualification grant. The initial file transfer returned
`colab upload exited 1` before the worker launcher ran. The available diagnostics establish
partial upload success but do not identify the failed file or root cause.

- Native restoration, fresh qualification and readiness did not run.
- Neither sizing process started. There were zero attempted, accepted or failed detector calls,
  zero scientific calls and no interrupted claim to seal. No predictions or GT were accessed.
- No official aggregate exists. Latency, throughput, Torch allocator memory, OOM risk and
  projections for later scientific workloads remain unmeasured.
- The controller stopped the task-owned assignment. Independent backend verification
  completed after 128.96 seconds with zero active assignments. There was no second allocation.

The live rate was 1.32 CU/hour. Starting, closing and follow-up balances all displayed
198.48 CU. The displayed change was zero. No itemized charge was available. Multiplying the
rate by the observed interval gives approximately 0.047 CU as a planning estimate only.

## Next attempt

The private transfer revision limits concurrency, records sanitized per-file outcomes and
checks assignment ownership before one bounded retransmission of a failed input. It checks
the entire uploaded inventory before launch. CPU fixtures passed. Live verification remains
pending. Retransmission applies only to initial files and cannot replay a detector call.

A new assignment requires fresh owner authorization. Follow the
[frozen sizing protocol](M8_S2_SIZING_EXECUTION.md) and [readiness contract](M8_S2_CANDIDATE_READINESS.md).
Persist the fresh qualification and readiness receipts before issuing a separate sizing-only
grant. Verify the first sealed process and claims off-worker before starting the second.
Aggregate on the original worker at the bound campaign path.

For owner-confirmed included compute units with no additional charge, the prospective
accounting convention is zero incremental USD/hour. The estimator accepts nonnegative rates.
This excludes subscription cost and replacement value. Record CU scenarios separately using
the live rate. No USD conversion or estimate was entered into an aggregate on this attempt.
