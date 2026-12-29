"""Times rust-infer and PyTorch on the same job and saves every raw timing.

python bench.py OUT.json [--prompt-tokens 16] [--new-tokens 16] [--runs 5]

Plug the computer in and close other programs first. Needs models/gpt2.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODEL = ROOT / "models" / "gpt2"
PYTORCH_THREADS = [1, 4]
MIN_RUNS = 5
MAX_SPREAD = 0.05


def command(*args):
    return subprocess.run(
        args, cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def cpu_name():
    if sys.platform == "darwin":
        return command("sysctl", "-n", "machdep.cpu.brand_string")
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def power():
    if sys.platform == "darwin":
        return command("pmset", "-g", "batt").splitlines()[0]
    return "unknown"


def ram_bytes():
    if hasattr(os, "sysconf"):
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return None


def build():
    """Builds rust-infer and returns the program cargo says it made. A fixed path
    could hold an old build."""
    lines = command("cargo", "build", "--release", "--locked", "--message-format=json")
    messages = [json.loads(line) for line in lines.splitlines()]
    [program] = [m["executable"] for m in messages if m.get("executable")]
    return program


def pytorch(prompt_tokens, new_tokens, runs, threads):
    """The same job as src/bench.rs. Runs in its own process, see `child`."""
    import torch
    import transformers
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    torch.set_num_threads(threads)
    model = GPT2LMHeadModel.from_pretrained(MODEL, dtype=torch.float32).eval()
    tokenizer = GPT2TokenizerFast.from_pretrained(ROOT / "assets" / "gpt2")
    text = (ROOT / "assets" / "bench_prompt.txt").read_text(encoding="utf-8")
    prompt = torch.tensor([tokenizer.encode(text)[:prompt_tokens]])
    assert prompt.shape[1] == prompt_tokens, "the prompt text is too short"

    @torch.inference_mode()
    def once(new_tokens):
        output, cache = [], None

        def step(ids):
            nonlocal cache
            # Like rust-infer, only score the last position.
            result = model(ids, cache=cache, use_cache=True, logits_to_keep=1)
            cache = result.cache
            best = result.logits[:, -1].argmax(-1, keepdim=True)
            output.append(int(best))
            return best

        start = time.perf_counter()
        last = step(prompt)
        prompt_seconds = time.perf_counter() - start

        start = time.perf_counter()
        for _ in range(new_tokens):
            last = step(last)
        return prompt_seconds, time.perf_counter() - start, output

    once(1)  # warm-up
    results = [once(new_tokens) for _ in range(runs)]
    assert all(r[2] == results[0][2] for r in results), "runs wrote other tokens"
    return {
        "engine": "pytorch",
        "version": torch.__version__,
        "transformers": transformers.__version__,
        "threads": threads,
        "prompt_tokens": prompt_tokens,
        "new_tokens": new_tokens,
        "prompt_seconds": [r[0] for r in results],
        "generate_seconds": [r[1] for r in results],
        "output": results[0][2],
    }


def child(job, threads):
    """Runs PyTorch in a new process, because the thread limits of the maths
    libraries it uses are only read when they load. On a Mac, Apple's Accelerate
    library ignores `torch.set_num_threads`, so it needs its own limit.

    On an M1, Accelerate keeps one core busy at either limit, so PyTorch is about
    as fast with 1 thread as with 4. That is how it works, not a wrong setting."""
    limits = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]
    env = os.environ | {name: str(threads) for name in limits}
    args = [sys.executable, __file__, "--pytorch", str(threads), *job]
    result = subprocess.run(args, env=env, check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(result.stdout)


def rust_infer(program, job):
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "out.json"
        command(program, "bench", *job, "--output", str(out))
        return json.loads(out.read_text())


def rate(result, step):
    tokens = result["prompt_tokens" if step == "prompt" else "new_tokens"]
    return tokens / statistics.median(result[f"{step}_seconds"])


def spread(result, step):
    seconds = result[f"{step}_seconds"]
    return (max(seconds) - min(seconds)) / statistics.median(seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?")
    parser.add_argument("--prompt-tokens", type=int, default=16)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--pytorch", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pytorch:
        result = pytorch(args.prompt_tokens, args.new_tokens, args.runs, args.pytorch)
        print(json.dumps(result))
        return
    if not args.out:
        parser.error("say where to save the results")
    if args.runs < MIN_RUNS:
        parser.error(f"saved results need at least {MIN_RUNS} runs")
    # The saved commit must be the code that ran.
    if command("git", "status", "--porcelain", "--untracked-files=no"):
        sys.exit("commit your changes first")
    commit = command("git", "rev-parse", "HEAD")
    with open(MODEL / "model.safetensors", "rb") as file:
        weights = hashlib.file_digest(file, "sha256").hexdigest()

    program = build()
    job = ["--prompt-tokens", str(args.prompt_tokens)]
    job += ["--new-tokens", str(args.new_tokens), "--runs", str(args.runs)]
    results = [rust_infer(program, job)]
    results += [child(job, threads) for threads in PYTORCH_THREADS]
    # Different text would mean different work, and an unfair comparison.
    assert all(r["output"] == results[0]["output"] for r in results), "outputs differ"
    if command("git", "rev-parse", "HEAD") != commit:
        sys.exit("the commit changed during the benchmark")

    report = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "weights_sha256": weights,
        "cpu": cpu_name(),
        "ram_bytes": ram_bytes(),
        "power": power(),
        "os": platform.platform(),
        "rustc": command("rustc", "--version"),
        "rustflags": os.environ.get("RUSTFLAGS", ""),
        "python": platform.python_version(),
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"{'engine':<12}{'threads':>8}{'prompt/s':>12}{'spread':>8}{'new/s':>10}{'spread':>8}")
    for r in results:
        print(
            f"{r['engine']:<12}{r['threads']:>8}"
            f"{rate(r, 'prompt'):>12.2f}{spread(r, 'prompt'):>8.1%}"
            f"{rate(r, 'generate'):>10.2f}{spread(r, 'generate'):>8.1%}"
        )
    if any(spread(r, step) > MAX_SPREAD for r in results for step in ("prompt", "generate")):
        print(f"warning: a spread is above {MAX_SPREAD:.0%}, so treat that number with care")


main()
