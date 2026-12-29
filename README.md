# rust-infer

GPT-2 inference on the CPU, written from scratch in Rust and checked against PyTorch layer by layer. The structure follows Karpathy's [llama2.c](https://github.com/karpathy/llama2.c).

The tensor operations, attention, tokenizer, sampler and weight loader are all in this repository. The only dependencies are `serde_json` for JSON and `fancy-regex` for GPT-2's text-splitting pattern.

## Try it

Get the binary for Windows or Linux from the [latest release](https://github.com/anshulkaithakkal/rust-infer/releases/latest), or build and install it with `cargo install --locked --path .` in a clone of this repository.

On a Mac, use `cargo install` for now. Releases after v0.1.0 include an Apple Silicon binary. It is not signed by Apple, so if macOS blocks it, run `xattr -d com.apple.quarantine rust-infer` in its folder.

The commands below assume `rust-infer` is on your PATH, which `cargo install` normally takes care of. For a downloaded binary, use its full path instead.

Then download the weights (548 MB):

```sh
mkdir -p models/gpt2
cd models/gpt2
curl -LO https://huggingface.co/openai-community/gpt2/resolve/main/config.json
curl -LO https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
cd ../..
```

And run it:

```sh
rust-infer generate --prompt "The meaning of life is" --n 20 --temperature 0
```

`rust-infer help` lists every option.

## Is it correct?

GPT-2 small is compared with PyTorch at 39 points: the embedding, every attention, MLP and block output, the final norm and the scores.

| What | Limit | Worst measured |
|---|---|---|
| Any stage, relative error per token | 1e-4 | 1.6e-5 |
| Any final score, absolute error | 1e-3 | 4.0e-4 |
| Next 50 greedy tokens, 3 prompts | identical | identical |

The limits were fixed before the first run. To see the comparison yourself, run the X-ray, which names the first stage that differs:

```sh
cd tools && uv sync && cd ..
tools/.venv/Scripts/python tools/make_reference.py xray models/gpt2 xray.safetensors   # Linux and macOS: .venv/bin/python
rust-infer xray --reference xray.safetensors
```

The test suite runs the same comparison on a tiny 2-layer model, so `cargo test --release` needs no download.

## How fast is it?

Much slower than PyTorch, before any optimisation. This is the starting point the faster versions are measured against, on an Apple M1:

| Tokens per second | Writing | Reading the prompt |
|---|---|---|
| rust-infer, 1 thread, no KV cache | 0.56 | 13.4 |
| PyTorch, 1 thread | 43.2 | 616 |
| PyTorch, 4 threads | 41.2 | 583 |

Each number is the median of 5 runs that read 16 tokens and write 16, from [this file](results/2026-12-28-m1-baseline-1.json). A second benchmark agreed within 2.1%. [results](results/README.md) has every raw timing, including the benchmarks that did not count and why.

The code on `main` has since gained a KV cache: it remembers what it has read and only computes the new token. That is not in the table yet. It still uses one core and no SIMD.

The version without a cache is kept, and the tests check that both give the same scores, bit for bit.

## Roadmap

- **v0.1** GPT-2 small matching PyTorch (this version)
- **v1** KV cache, multithreading and SIMD, benchmarked against PyTorch on the CPU
- **v2** int8 weights, and the encoder of [Presto](https://github.com/nasaharvest/presto), a small transformer from NASA Harvest that reads satellite time series

## License

MIT. The GPT-2 tokenizer files in `assets/gpt2` come from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2), also under MIT.
