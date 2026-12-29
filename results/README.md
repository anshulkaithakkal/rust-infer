# Benchmark results

Each file is one run of `tools/bench.py`. It holds every raw timing, the machine, the versions and the commit that was measured.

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
