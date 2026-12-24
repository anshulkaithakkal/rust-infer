"""Records what PyTorch computes at every stage of GPT-2.

python make_reference.py tiny            small random model, for the test suite
python make_reference.py gpt2 FOLDER     real GPT-2, for the parity tests
python make_reference.py xray FOLDER OUT [PROMPT]   every stage of real GPT-2
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

ROOT = Path(__file__).parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
PROMPTS = [
    "The meaning of life is",
    "def add(a, b):\n    return a + b\n\ndef",
    "In 1969, astronauts landed on the",
]


@torch.no_grad()
def record(model, ids):
    """Runs the model and returns the output of every stage."""
    stages, hooks = {}, []

    def save(name):
        def hook(_module, _inputs, output):
            output = output[0] if isinstance(output, tuple) else output
            stages[name] = output.reshape(len(ids), -1).clone()

        return hook

    t = model.transformer
    hooks.append(t.drop.register_forward_hook(save("embedding")))
    for i, block in enumerate(t.h):
        hooks.append(block.attn.register_forward_hook(save(f"block {i} attention")))
        hooks.append(block.mlp.register_forward_hook(save(f"block {i} mlp")))
        hooks.append(block.register_forward_hook(save(f"block {i}")))
    hooks.append(t.ln_f.register_forward_hook(save("final norm")))
    stages["logits"] = model(torch.tensor([ids]), use_cache=False).logits[0].clone()
    stages["tokens"] = torch.tensor(ids, dtype=torch.float32)
    for hook in hooks:
        hook.remove()
    return stages


def write(path, tensors):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, path)
    print(f"wrote {path.name}: {path.stat().st_size} bytes")


def tiny():
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=256, n_positions=64, n_embd=32, n_head=4, n_layer=2
    )
    model = GPT2LMHeadModel(config).eval()
    # New models start with zero biases and unit norms, which would hide bugs
    # in how those are loaded. Shake every weight.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    folder = FIXTURES / "tiny"
    write(folder / "model.safetensors", model.transformer.state_dict())
    keep = ["vocab_size", "n_positions", "n_embd", "n_head", "n_layer"]
    values = {k: getattr(config, k) for k in keep}
    values["layer_norm_epsilon"] = config.layer_norm_epsilon
    (folder / "config.json").write_text(
        json.dumps(values, indent=2) + "\n", encoding="ascii", newline="\n"
    )
    ids = torch.randint(0, 256, (24,)).tolist()
    write(folder / "reference.safetensors", record(model, ids))


def load(folder):
    model = GPT2LMHeadModel.from_pretrained(folder, dtype=torch.float32).eval()
    return model, GPT2TokenizerFast.from_pretrained(ROOT / "assets" / "gpt2")


@torch.no_grad()
def gpt2(folder):
    model, tokenizer = load(folder)
    for n, prompt in enumerate(PROMPTS):
        ids = tokenizer.encode(prompt)
        count = len(ids)
        logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1].clone()
        for _ in range(50):
            scores = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
            ids.append(int(scores.argmax()))
        write(
            FIXTURES / "gpt2" / f"{n}.safetensors",
            {
                "tokens": torch.tensor(ids, dtype=torch.float32),
                "prompt_length": torch.tensor([count], dtype=torch.float32),
                "logits": logits,
            },
        )
        print(repr(tokenizer.decode(ids)).encode("ascii", "backslashreplace").decode())


match sys.argv[1:]:
    case ["tiny"]:
        tiny()
    case ["gpt2", folder]:
        gpt2(folder)
    case ["xray", folder, out, *prompt]:
        model, tokenizer = load(folder)
        ids = tokenizer.encode(prompt[0] if prompt else PROMPTS[0])
        write(Path(out), record(model, ids))
    case _:
        sys.exit(__doc__)
