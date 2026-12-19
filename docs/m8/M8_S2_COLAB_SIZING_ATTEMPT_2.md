# M8 P1-S2 Colab engineering sizing attempt 2

**December 13, 2026 · Incomplete · S2_RUNTIME_SIZED=false**

The second T4 stopped during initial upload. The [first transfer failure](M8_S2_COLAB_SIZING_ATTEMPT_1.md)
and the [earlier successful restoration and readiness](../PROJECT_STATUS.md#colab-t4-restore-and-zero-forward-readiness)
belong to separate assignments. The October 280-call repeatability result remains historical.

## Preparation and staging

The scientific source remained at `e9df1b72657d11f7f1bb14720421f1a9ad56b05a`.
CPU checks verified 26 qualification parts, six native bundle parts, 59 supplemental
parts and the three reassembled digests. The offline rehearsal checked all 18 ordered
positions per process through KITTI frame 322 and rejected a missing frame. Eight mocked
transfer cases, the sizing rehearsal, watchdog tests and a Drive acknowledgment check passed.

The controller verified a single Tesla T4 with 15,360 MiB, compute capability 7.5 and
driver 580.82.07. It bound a fresh qualification-only grant. Two upload lanes reported
14 successful uploads out of 99 required files. These were local CLI results. Remote
inventory verification never ran.

| Initial file | Bytes | First attempt | One retransmission |
| --- | ---: | ---: | ---: |
| `input-part-003.bin` | 6,291,456 | Timeout after 30.922 s | Success in 24.470 s |
| `input-part-005.bin` | 6,291,456 | Timeout after 30.982 s | Timeout after 31.146 s |

Each retransmission required the same session, assignment and file digest. No HTTP status
was available for the terminal failure. The installed CLI uses a separate contents client
with 30-second connect and 300-second read settings. The general client timeout override
does not change that pair. Elapsed time alone cannot identify the failing network operation.

## Outcome and accounting

The worker launcher never ran. There was no restoration, native compilation, input gate,
runtime binding, structural qualification or readiness on this assignment. No sizing grant,
claim or process existed. No interruption required sealing. Warmups, measured forwards,
scientific calls and ground-truth accesses were all zero. No official aggregate exists.
Initialization time, latency, throughput, allocator memory, per-arm scaling and future
workload projections remain unmeasured.

The controller stopped the assignment after 213.18 seconds. Independent backend verification
completed at 218.28 seconds. Both the closing and follow-up listings showed zero assignments.
The displayed balance was 198.48 CU before and during staging and 198.45 CU at both later
checks. The observed decrease was 0.03 CU. At 1.32 CU/hour the entire interval corresponds
to about 0.080 CU by simple multiplication. No settled itemized charge was available.

## Next gate

A private CPU rehearsal capped transport fragments at 3 MiB. All 12 mocked cases passed.
The success case reassembled and verified 99 files from 189 uploads, using the actual
91 parts and fixtures for the grant and job. Live reliability and transfer time remain
unverified. Allow at most one retransmission per original file during initial transport only. Require a
complete remote digest check before launch. Never replay an execution command or detector call.
Fresh owner authorization is required. Follow the [readiness contract](M8_S2_CANDIDATE_READINESS.md)
and [sizing protocol](M8_S2_SIZING_EXECUTION.md) on the new worker. Preserve readiness before
issuing a separate sizing grant and verify the first sealed process off-worker before the
second. Aggregate on the original worker. Repeatability and full-corpus work remain unauthorized.
