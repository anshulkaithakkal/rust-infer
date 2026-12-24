"""Writes the reference tokenizer's IDs for some awkward text."""

import json
from pathlib import Path

from transformers import GPT2TokenizerFast

ROOT = Path(__file__).parent.parent
OUT = ROOT / "tests" / "fixtures" / "tokenizer.json"

TEXTS = [
    "",
    " ",
    "Hello world",
    "The meaning of life is",
    "I'll say it's what they've said, we're sure I'd don't I'M IT'S",
    "  leading, trailing  and   inner spaces  ",
    "tabs\tand\nnew\n\nlines\r\n \n  end\n",
    "fn main() {\n    let x: Vec<f32> = vec![0.0; 768];\n}\n",
    "def f(x):\n\treturn x**2 + 3.14159e-10  # comment",
    "Numbers 0 42 1234567890 ½ ² Ⅷ ٣",
    "naïve café Straße Łódź İstanbul",
    "नमस्ते दुनिया, आप कैसे हैं?",
    "こんにちは世界。你好，世界！ 안녕하세요",
    "مرحبا بالعالم שלום עולם",
    "👋🌍 👩‍💻 🇮🇳 👍🏽",
    "e\u0301 combining, zero\u200bwidth, nbsp\u00a0here, wide\u3000space",
    "control \x00\x01\x1b\x7f\x85 bytes",
    "separators \x1c\x1d\x1e\x1f here",
    "<|endoftex|> and !!!???...---===",
    "supercalifragilisticexpialidocious antidisestablishmentarianism",
    "a" * 300,
    " " * 50 + "x" + "\n" * 20,
    "https://example.com/path?query=1&other=two#frag",
]

tokenizer = GPT2TokenizerFast.from_pretrained(ROOT / "assets" / "gpt2")
cases = [{"text": t, "ids": tokenizer.encode(t)} for t in TEXTS]
OUT.write_text(json.dumps(cases, indent=0) + "\n", encoding="ascii", newline="\n")
print(f"wrote {len(cases)} cases, {OUT.stat().st_size} bytes")
