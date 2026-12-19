# M8 P1-S2 Colab T4 engineering sizing

**December 13, 2026 · Official aggregate accepted · 36 engineering forwards · Zero scientific calls**

The reviewed runner at `e9df1b72657d11f7f1bb14720421f1a9ad56b05a` completed the
[frozen sizing protocol](M8_S2_SIZING_EXECUTION.md). Two independent processes each
initialized DSVT-Pillar with TransFusion and ran two warmups followed by the same 16 ordered
conditions. The worker discarded predictions immediately. Ground truth and the evaluator
remained unloaded. These measurements establish runtime feasibility for the selected inputs.
They do not measure detection quality or establish a full-corpus memory bound.

## Recovery and verification

The [first](M8_S2_COLAB_SIZING_ATTEMPT_1.md) and [second](M8_S2_COLAB_SIZING_ATTEMPT_2.md)
Colab sizing attempts ended during staging. A separate recovery authorization covered
the following two sequential assignments.

1. **Third staging failure.** Two 3 MiB fragments of `input-part-000.bin` timed out after
   31.592 and 31.069 seconds. Concurrent failures exhausted the shared allowance for the
   original file before retransmission. No HTTP status was available. No launcher, sizing
   grant, claim or detector call followed. Independent removal took 108.58 seconds from
   allocation start.
2. **Successful sizing.** A single binary stream over the official Colab SSH command
   verified 189 fragments, 99 original files and all three reassembled archives before
   launch. The receiver matched the fresh identity. No retry or reconnect was needed.
   The 564,887,441 bytes took 1,749.07 seconds including verification. This transfer used
   only selected assets. No account-wide Drive mount was required.

For reproduction, verify the reviewed checkout, three historical Git objects, input hashes
and all 18 ordered positions offline. The three archives contain 26 qualification parts,
six native bundle parts and 59 GT-free supplemental parts through KITTI frame 322. Check
the private manifest before extraction. Follow the [restore handoff](../PROJECT_STATUS.md#reproducing-the-restore-on-another-authorized-worker)
and [readiness contract](M8_S2_CANDIDATE_READINESS.md) with a fresh worker-specific grant.

The successful worker exposed one Tesla T4, 15,360 MiB by provider inventory, compute
capability 7.5 and driver 580.82.07. Isolated NVML and the CUDA 11.8 development gate
passed. Python 3.10.22 loaded Torch 2.1.0+cu118 followed by TensorRT 8.6.1. The environment
used torchvision 0.16.0+cu118, NumPy 1.23.5, spconv 2.3.8 and torch-scatter 2.1.2+pt21cu118.
All seven `sm_75` extensions passed restoration and import checks against DSVT
`8cfc2a6f23eed0b10aabcdc4768c60b184357061`. Native compilation count was zero.

| Gate | Accepted evidence |
| --- | --- |
| Input and binding | 1,712/1,712 conditions and a fresh policy bound to the worker and extension hashes |
| Structural qualification | 28/28 exact XYZIT inputs, 7/7 B2–A2 and 7/7 D2–C2 CUDA coordinate identities |
| Candidate readiness | Frozen checkpoint initialized on `cuda:0`, eval mode, synchronized, zero forwards |
| Sizing | Distinct readiness-bound grant, two sealed 18-call processes with independent process identities |
| Aggregation | Accepted on the original worker CPU at the bound campaign path |

The controller verified readiness off-worker before issuing the sizing grant. It checked
the first sealed attempt and claim ledger off-worker before releasing the second process.
Both snapshots preserve identical first-attempt files. There were no replayed calls.

## Measured timing and allocator use

Latency in milliseconds covers batch preparation, the detector call, output disposal and
CUDA synchronization. Reconstruction and input hash verification occur outside the timer.
The 32 measured calls exclude all four warmups. Throughput is the reciprocal of mean
synchronized call time. Percentiles use linear interpolation between ordered observations.

| Group | Calls | Min | Mean | Median | p90 | p95 | Max | Calls/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both processes | 32 | 331.80 | 399.69 | 391.75 | 466.65 | 491.76 | 510.36 | 2.50 |
| Process 1 | 16 | 334.99 | 401.00 | 395.17 | 478.69 | 491.18 | 493.36 | 2.49 |
| Process 2 | 16 | 331.80 | 398.37 | 380.51 | 462.55 | 475.74 | 510.36 | 2.51 |
| B2 | 8 | 429.42 | 469.37 | 465.56 | 498.46 | 504.41 | 510.36 | 2.13 |
| C2 | 8 | 331.80 | 378.14 | 364.99 | 435.19 | 439.02 | 442.85 | 2.64 |
| D2 | 8 | 351.43 | 374.71 | 365.17 | 408.07 | 416.46 | 424.86 | 2.67 |
| F2 | 8 | 337.92 | 376.53 | 379.98 | 405.01 | 409.87 | 414.74 | 2.66 |

Initialization took 8.530 and 9.280 seconds. Process mean latencies differed by 2.63 ms.
The median absolute difference between matching conditions was 12.68 ms. The slowest
warmup took 1,924.89 ms. A cold start can exceed the measured-call maximum.

Torch reported 35.36 MiB allocated before each measured call. The runner reset peak
statistics before timing each call. Values below are MiB across the eight measured
observations per arm. Reservation reflects allocator history and can persist across arms.

| Arm | Mean peak allocated | Max peak allocated | Max reserved after |
| --- | ---: | ---: | ---: |
| B2 | 2,793.60 | 2,818.41 | 6,858 |
| C2 | 1,544.53 | 1,555.61 | 6,860 |
| D2 | 1,544.53 | 1,555.61 | 6,860 |
| F2 | 1,540.91 | 1,553.55 | 6,860 |

The maxima including warmups were also 2,818.41 MiB allocated and 6,860 MiB reserved.
Torch reported 14,912.69 MiB of device capacity. Allocator counters omit some non-Torch
allocations and cannot establish total device peak usage or free headroom.

## Wall time and accounting

| Successful assignment interval | Seconds |
| --- | ---: |
| Initial transfer and verification | 1,749.070 |
| Environment preparation including development and import checks | 308.448 |
| Native restoration | 19.640 |
| Input gate, runtime binding, qualification and readiness | 92.307 |
| Sizing processes 1 and 2 | 187.246 + 186.753 |
| Official aggregation | 0.415 |
| Remaining allocation, staging, evidence handling and teardown | 114.151 |
| **Allocation through independent removal** | **2,658.030** |

Initialization and all 36 timed calls together occupied 33.985 seconds. The other
340.014 seconds inside the sizing processes include reconstruction, hash checks, process
startup and persistence. The runner did not time those components separately. The
two-process interval averaged 0.096 calls/s including warmups and all process overhead.

Both workers reported 1.32 CU/hour while allocated. Elapsed estimates were 0.040 and
0.975 CU, or 1.014 CU combined before rounding. Independent listings confirmed both
assignments absent. Before and during each assignment the account displayed 198.45 CU.
The first closing balance was unchanged. The second closing and follow-up balances were
197.09 CU. Another assignment remained active after teardown. The account-wide 1.36 CU
decrease cannot be attributed solely to these workers. No itemized charge was available.

## Future workloads, estimates only

The official estimator multiplies call count by observed call latency and adds fresh
initializations at the same statistic. The maximum scenario uses the largest measured
call and initialization. It is not an upper bound. Convert hours at 1.32 CU/hour.
The owner-approved incremental cash input was zero USD/hour for included units, excluding
subscription cost and replacement value.

| Workload | Calls | Starts | Median h | Median CU | Observed-max h | Observed-max CU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeatability | 280 | 10 | 0.0552 | 0.0729 | 0.0655 | 0.0864 |
| One full pass | 1,712 | 1 | 0.1888 | 0.2492 | 0.2453 | 0.3238 |
| Three full passes | 5,136 | 3 | 0.5663 | 0.7475 | 0.7358 | 0.9713 |
| Combined | 5,416 | 13 | 0.6215 | 0.8204 | 0.8013 | 1.0577 |

**Planning sensitivity.** If the observed process residual of 9.445 s per call persisted,
and one setup cost 2,284.031 s outside sizing, combined work would take about 15.47–15.64 h
and 20.41–20.65 CU. Four setups instead of one bring the higher scenario to 23.16 CU.
A provisional 30 CU reserve would use 15% of a 200 CU month. Full-corpus staging volume,
scientific output handling, reconstruction mix and session longevity remain unmeasured.
Check required frame coverage and the time available for an uninterrupted process before
committing to a run. Measure actual wall time on a separately authorized repeatability
worker before budgeting full passes. Retain hash-verified parts and the native bundle,
and reuse them only after fresh identity and compatibility checks.

## Occupancy hypothesis

Across 16 deliberately selected conditions from nine source frames, average each condition
over the two processes. Fit linear models with an intercept, holding out all arms of one
source frame at a time. Mean absolute errors over the 16 held-out condition predictions
were as follows.

| Predictors | Latency error (ms) | Peak allocated error (MiB) |
| --- | ---: | ---: |
| Point count | 29.43 | 0.37 |
| CPU candidate pillar count | 37.08 | 510.24 |
| Both | 15.50 | 0.36 |

In this small selection, point count explained most of the variation in peak allocation.
Candidate pillar count added information for latency. For example, B2 frames 322 and 69
had similar point counts but 14,163 versus 32,774 candidate pillars and mean latencies of
434.39 versus 501.86 ms. Candidate pillars are an analytical occupancy proxy. The comparison
cannot isolate causality or predict transfer to another sensor. Testing a region-adaptive
policy at equal budgets remains a [separate research hypothesis](../ROADMAP.md#research-backlog).

## Decision and evidence

The private capsule preserves the inputs by digest, authorization chain, sealed claims,
telemetry and accounting. Official aggregate SHA-256
`def87881e22cab7911974ba764fe0fe581f5b116af6f651be5cff0909ed689ad`.

- `S2_RUNTIME_SIZED=true`
- `S2_REPEATABILITY_AUTHORIZED=false`
- `S2_FULL_CORPUS_AUTHORIZED=false`

The October 280-call result remains historical. Future scientific execution requires
fresh owner review, runtime qualification and separate authorization.
