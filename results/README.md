# Benchmark results

Each file is one run of `tools/bench.py`. It holds every raw timing, the machine, the versions and the commit that was measured.

## Version 0.2.0 on an Apple M1, 2026-12-28

Measured on commit `af4dfbc`, tagged `v0.2.0`, with the KV cache. The job, the limits and the rule for which files count are the same as for the baselines below. These were the only two runs.

| File | Counts | Mac idle before | Mac idle after |
|---|---|---|---|
| `2026-12-28-m1-v0.2.0-1.json` | yes | 93% | 93% |
| `2026-12-28-m1-v0.2.0-2.json` | yes | 92% | 92% |

Tokens per second, median of 5:

| | File 1 | File 2 | Difference |
|---|---|---|---|
| rust-infer, 1 thread, writing | 9.88 | 9.89 | 0.1% |
| rust-infer, 1 thread, reading | 13.77 | 13.77 | 0.0% |
| PyTorch, 1 thread, writing | 42.44 | 42.49 | 0.1% |
| PyTorch, 1 thread, reading | 611.96 | 612.07 | 0.0% |
| PyTorch, 4 threads, writing | 40.08 | 40.06 | 0.1% |
| PyTorch, 4 threads, reading | 572.63 | 570.40 | 0.4% |

The single timings of PyTorch reading with 4 threads varied more than the rest: the slowest and fastest were 7% apart in file 1 and 12% in file 2. That step takes only about 28 ms, so a short interruption shows. The medians still agree.

## Baselines on an Apple M1, 2026-12-28

Measured on commit `cc6b425`, before the KV cache: read 16 tokens, write 16, 5 timed runs of each engine.

A file counts only if the Mac was on mains power and at least 90% idle both before and after it. This rule was set after file 2, whose timings missed the 5% limit, and it looks only at how busy the Mac was, never at the timings.

| File | Counts | Mac idle before | Mac idle after |
|---|---|---|---|
| `2026-12-28-m1-baseline-1.json` | yes | 92% | 95% |
| `2026-12-28-m1-baseline-2.json` | no | 95% | 49%: macOS started indexing |
| `2026-12-28-m1-baseline-3.json` | no | 65%: macOS was indexing | 94% |
| `2026-12-28-m1-baseline-4.json` | yes | 94% | 92% |

Tokens per second, median of 5:

| | File 1 | File 4 | Difference |
|---|---|---|---|
| rust-infer, 1 thread, writing | 0.56 | 0.56 | 1.1% |
| rust-infer, 1 thread, reading | 13.41 | 13.67 | 1.9% |
| PyTorch, 1 thread, writing | 43.23 | 42.35 | 2.1% |
| PyTorch, 1 thread, reading | 616.06 | 607.61 | 1.4% |
| PyTorch, 4 threads, writing | 41.20 | 40.70 | 1.2% |
| PyTorch, 4 threads, reading | 583.05 | 580.99 | 0.4% |

The limit for the difference was 5%. PyTorch is about as fast with 1 thread as with 4 here, because Apple's Accelerate library does the matrix work and keeps one core busy at either setting.
