# rust-infer

GPT-2 inference on the CPU, written from scratch in Rust and checked against PyTorch layer by layer. The structure follows Karpathy's [llama2.c](https://github.com/karpathy/llama2.c).

The tensor operations, attention, tokenizer, sampler and weight loader are all in this repository. The only dependencies are `serde_json` for JSON and `fancy-regex` for GPT-2's text-splitting pattern.

## Try it

Get the binary for Windows, Linux or an Apple Silicon Mac from the [latest release](https://github.com/anshulkaithakkal/rust-infer/releases/latest), or build and install it with `cargo install --locked --path .` in a clone of this repository. The Mac binary is not signed by Apple, so if macOS blocks it, run `xattr -d com.apple.quarantine rust-infer` in its folder.

The commands below assume `rust-infer` is on your PATH, which `cargo install` normally takes care of. For a downloaded binary, use its full path instead.

Then get the weights once (548 MB), and write some text from any folder:

```sh
rust-infer download
rust-infer generate --prompt "The meaning of life is" --n 20 --temperature 0
```

`download` runs your computer's own `curl`. Windows and macOS include it, on Linux you may have to install it. It checks the SHA-256 of what arrives before using it, and continues where it stopped if it is interrupted. It prints the folder it used, normally `~/.cache/rust-infer/gpt2`, or `%LOCALAPPDATA%\rust-infer\gpt2` on Windows. Delete that folder to get the space back.

`rust-infer help` lists every option.

## Is it correct?

GPT-2 small is compared with PyTorch at 39 points: the embedding, every attention, MLP and block output, the final norm and the scores.

| What | Limit | Worst measured |
|---|---|---|
| Any stage, relative error per token | 1e-4 | 1.6e-5 |
| Any final score, absolute error | 1e-3 | 4.0e-4 |
| Next 50 greedy tokens, 3 prompts | identical | identical |

The limits were fixed before the first run. To see the comparison yourself, run the X-ray in a clone of this repository. It names the first stage that differs:

```sh
rust-infer download --model models/gpt2
cd tools && uv sync && cd ..
tools/.venv/Scripts/python tools/make_reference.py xray models/gpt2 xray.safetensors   # Linux and macOS: .venv/bin/python
rust-infer xray --reference xray.safetensors
```

The test suite runs the same comparison on a tiny 2-layer model, so `cargo test --release` needs no download.

## How fast is it?

Still about 4 times slower than PyTorch at writing, but 18 times faster than where it started. On an Apple M1:

| Tokens per second | Writing | Reading the prompt |
|---|---|---|
| rust-infer 0.1, 1 thread, no KV cache | 0.56 | 13.4 |
| **rust-infer 0.2**, 1 thread, KV cache | **9.88** | 13.8 |
| PyTorch, 1 thread | 43.2 | 616 |
| PyTorch, 4 threads | 41.2 | 583 |

Each number is the median of 5 runs that read 16 tokens and write 16, from [this file](results/2026-12-28-m1-v0.2.0-1.json) for version 0.2 and [this one](results/2026-12-28-m1-baseline-1.json) for the rest. Each was repeated, and the medians agreed within 2.1%. PyTorch was timed again next to version 0.2 and came out up to 3% slower, so the table keeps its faster numbers. [results](results/README.md) has every raw timing, including the benchmarks that did not count and why.

The jump in version 0.2 comes from the KV cache: it remembers what it has read and only computes the new token. Reading the prompt gains nothing from that, because every token there is new. It still uses one core and no SIMD, which is what version 1 is for.

The version without a cache is kept, and the tests check that both give the same scores, bit for bit.

## Roadmap

- **v0.1** GPT-2 small matching PyTorch
- **v0.2** KV cache, one-command setup and a Mac binary (this version)
- **v1** Multithreading and SIMD, benchmarked against PyTorch on the CPU
- **v2** int8 weights, and the encoder of [Presto](https://github.com/nasaharvest/presto), a small transformer from NASA Harvest that reads satellite time series

## License

MIT. The GPT-2 tokenizer files in `assets/gpt2` come from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2), also under MIT.
