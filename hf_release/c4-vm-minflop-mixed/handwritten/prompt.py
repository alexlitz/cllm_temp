"""Chat-style interface: the c4 compiler is the system prompt.

    from c4vm_minflop_mixed.prompt import chat
    reply = chat("int main(){ printf(\\"%d\\\\n\\", 6*7); return 0; }")
    # '<think>...compiled program...</think>42\\n'

Message format (``CHAT_TEMPLATE``, also in tokenizer_config.json):

    <|system|>{compiler bytecode}<|end|>
    <|user|>{C source}[<|stdin|>{input bytes}]<|end|>
    <|assistant|><think>{compiled program}</think>{stdout}<|end|>

The system message is literally the compiler's bytecode (one packed instruction word
per line).  ``generate`` runs that bytecode on the machine with the user's source as
input, loads the program it prints, runs that on the machine too, and returns the
assistant turn.  Nothing is compiled on the host.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from . import api

SPECIAL = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|stdin|>",
           "<think>", "</think>", "<|exit|>"]
CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}")


class ByteTokenizer:
    """256 byte tokens + the special tokens above (ids 256..)."""

    def __init__(self):
        self.special = {t: 256 + i for i, t in enumerate(SPECIAL)}
        self.inv = {v: k for k, v in self.special.items()}

    @property
    def vocab_size(self) -> int:
        return 256 + len(SPECIAL)

    def encode(self, text: str) -> List[int]:
        out, i = [], 0
        while i < len(text):
            for t, tid in self.special.items():
                if text.startswith(t, i):
                    out.append(tid)
                    i += len(t)
                    break
            else:
                out.extend(text[i].encode("latin-1"))
                i += 1
        return out

    def decode(self, ids: List[int]) -> str:
        return "".join(self.inv[i] if i >= 256 else chr(i) for i in ids)

    def apply_chat_template(self, messages: List[Dict[str, str]],
                            add_generation_prompt: bool = True) -> str:
        s = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)
        return s + ("<|assistant|>" if add_generation_prompt else "")


def system_prompt() -> str:
    """The compiler bytecode, one packed word per line (the system message)."""
    sp = json.load(open(api._SP_PATH))
    lines = [str(len(sp["code"]))] + [str(w) for w in sp["code"]]
    lines += [str(len(sp["data"]))] + [str(b) for b in sp["data"]]
    return "\n".join(lines)


def _parse_system(text: str):
    nums = [int(t) for t in text.split()]
    nc = nums[0]
    code = nums[1:1 + nc]
    nd = nums[1 + nc]
    return code, nums[2 + nc:2 + nc + nd]


def generate(messages: List[Dict[str, str]], engine: str = "minflop",
             max_steps: int = 50_000_000) -> str:
    """Produce the assistant turn for ``messages`` by running the machine."""
    sys_msg = next((m["content"] for m in messages if m["role"] == "system"), system_prompt())
    user = [m["content"] for m in messages if m["role"] == "user"][-1]
    src, _, stdin = user.partition("<|stdin|>")
    cc_code, cc_data = _parse_system(sys_msg)
    # phase 1: the system-prompt program (the compiler) runs on the machine
    code, mem_init = api._load_words(cc_code, cc_data, ["cc"])
    r = api._execute(code, mem_init, api.link_stdlib(src).encode() + b"\0", engine, max_steps)
    nums = [int(t) for t in r.stdout.split()]
    nc = nums[0]
    words, data = nums[1:1 + nc], nums[2 + nc:2 + nc + nums[1 + nc]]
    # phase 2: the program it produced runs on the machine
    out = api.run_program(words, data, stdin.encode("latin-1"), engine=engine,
                          max_steps=max_steps)
    think = " ".join(str(w) for w in words)
    return (f"<think>{think}</think>{out.stdout.decode('latin-1')}"
            f"<|exit|>{out.exit_code}<|end|>")


def chat(source: str, stdin: str = "", engine: str = "minflop") -> str:
    user = source + (f"<|stdin|>{stdin}" if stdin else "")
    return generate([{"role": "system", "content": system_prompt()},
                     {"role": "user", "content": user}], engine=engine)


def write_tokenizer_files(out_dir: str) -> None:
    """tokenizer_config.json + special_tokens_map.json for the HF repo."""
    tok = ByteTokenizer()
    json.dump({"tokenizer_class": "ByteTokenizer", "vocab_size": tok.vocab_size,
               "chat_template": CHAT_TEMPLATE, "additional_special_tokens": SPECIAL,
               "bos_token": None, "eos_token": "<|end|>",
               "auto_map": {"AutoTokenizer": ["c4vm_minflop_mixed.prompt.ByteTokenizer", None]}},
              open(os.path.join(out_dir, "tokenizer_config.json"), "w"), indent=1)
    json.dump({"eos_token": "<|end|>", "additional_special_tokens": SPECIAL},
              open(os.path.join(out_dir, "special_tokens_map.json"), "w"), indent=1)
