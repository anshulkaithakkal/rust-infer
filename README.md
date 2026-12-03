# rust-infer

A from-scratch transformer inference engine in Rust, modeled on Karpathy's llama2.c.

**Status:** in progress.
**Plan:** v0 runs GPT-2 small matching PyTorch outputs → v1 KV cache, multithreading, SIMD with benchmarks vs PyTorch CPU → v2 int8 quantization and Presto support.
