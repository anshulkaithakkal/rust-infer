# Contributing

The goal is to keep matching PyTorch's output while generating text faster than PyTorch on the CPU.

## Checks

```sh
sh scripts/check.sh     # format, lint and tests, as in CI. Must pass before every push

# Real GPT-2 against PyTorch. Download the weights first, as shown in the README.
GPT2_DIR=models/gpt2 cargo test --release --test model_parity -- --ignored --nocapture
```

## Engineering rules

- The plain scalar path is the reference. Never remove it. Test each faster path against it.
- Never weaken a check to make a change pass. That covers tolerances, assertions, ignored tests, CI
  jobs, fixtures and the `tools/` scripts that generate them. If a check itself is wrong, fix it in
  its own PR and explain why.
- A PR that affects numerical output needs a passing real GPT-2 run, locally or in CI's `gpt2-parity`
  job. A skipped run does not count.
- Every `unsafe` block has a `SAFETY:` comment saying why it is sound, and a test that reaches its
  edges.
- Kernels, threading and the cache are written here. Discuss a new dependency in an issue first.

## Benchmark rules

- Use the same weights, prompt, token count and thread count for every engine.
- PyTorch runs with its KV cache on and gradients off.
- Report prompt processing and generation separately, as the median of at least 5 runs.
- Record the machine, versions, commit and raw timings in a committed results file.
- README performance numbers come only from those files. Publish losses too. (The v0.1 speed predates
  this rule. Issue #8 replaces it.)

## Workflow

1. Open an issue with a goal, a pass/fail limit and what is out of scope. Set the limit before
   measuring.
2. Use one branch and one PR per module, tests included. Fill in the PR template and link the issue.
3. PRs are squashed into `main` once CI passes.
