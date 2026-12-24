"""Writes PyTorch's answers for each basic operation to a small test fixture."""

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.activations import ACT2FN
from transformers.pytorch_utils import Conv1D

OUT = Path(__file__).parent.parent / "tests" / "fixtures" / "ops.safetensors"

torch.manual_seed(0)
t = {}

# Conv1D is the layer GPT-2 really uses. Its weight is inputs x outputs.
layer = Conv1D(12, 16)
torch.nn.init.normal_(layer.weight)
torch.nn.init.normal_(layer.bias)
t["linear.x"] = torch.randn(5, 16)
t["linear.w"], t["linear.b"] = layer.weight.detach(), layer.bias.detach()
t["linear.out"] = layer(t["linear.x"]).detach()

# The last row is far outside the range where e^x fits in an f32.
t["softmax.x"] = torch.randn(4, 9) * torch.tensor([[1.0], [5.0], [20.0], [500.0]])
t["softmax.x"][1, 5:] = -torch.inf
t["softmax.out"] = torch.softmax(t["softmax.x"], dim=-1)

t["norm.x"] = torch.randn(4, 32) * 3 + 1
t["norm.scale"], t["norm.shift"] = torch.randn(32), torch.randn(32)
t["norm.out"] = torch.nn.functional.layer_norm(
    t["norm.x"], (32,), t["norm.scale"], t["norm.shift"], 1e-5
)

t["gelu.x"] = torch.linspace(-8, 8, 161)
t["gelu.out"] = ACT2FN["gelu_new"](t["gelu.x"])

save_file({k: v.contiguous() for k, v in t.items()}, OUT)
print(f"wrote {OUT.name}: {OUT.stat().st_size} bytes")
