"""Small public API over the vendored END-park build.

    vm = build()                         # construct the weights from code (CPU, a few minutes)
    code = compile_c("int main(){ return 6*7; }")
    r = run(vm.model, code)              # plain greedy loop, input_ids only
    r.exit_code, r.halted, r.frames

Nothing here computes machine state for the model: the host builds the prompt token
ids once, runs the ordinary token-by-token loop, and decodes the emitted tokens.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from . import isa
from . import compiler32 as _C
from . import autonomous_qwen05b_divmod_endpark as _M
from .sparse_io import load_sparse as _load_sparse

FRAME = 35
_MASK = 0xFFFFFFFF
_WORD = 4
_IO_OPS = {isa.OPEN, isa.READ, isa.CLOS, isa.PRTF, isa.MALC, isa.FREE, isa.MSET, isa.MCMP}
_SLOT_OPS = {int(isa.LEA), int(isa.ENT), int(isa.ADJ)}
MAX_INSTRUCTIONS = 256          # fetch verified up to this many instructions
MAX_POSITIONS = 32768           # the stock config's max_position_embeddings


@dataclass
class RunResult:
    frames: List[Dict[str, int]]
    halted: bool
    exit_code: Optional[int]
    emitted_tokens: int
    emitted_ids: List[int] = field(repr=False, default_factory=list)


def build(device: Optional[str] = None, verbose: bool = False, version: int = _M.DEFAULT_VERSION):
    """Construct the weights from code.  Returns the build object (``.model`` is a stock
    ``Qwen2ForCausalLM``).  ``version=1`` rebuilds the first release (sha256 5bccf8bb...ee09)."""
    return _M.build(device=device, verbose=verbose, version=version)


def load_sparse(path, device: Optional[str] = None):
    """Rebuild the model from a sparse export made by tools/build_weights.py."""
    return _load_sparse(path, device=device)


def assemble(prog) -> List[isa.Instr]:
    """[("IMM", 42), ("HALT", 0)] -> instruction list."""
    return isa.assemble(prog)


def compile_c(source: str) -> List[isa.Instr]:
    """Compile a C program for the standalone adapter the corpus results use: ``main``
    takes no arguments, there is no data segment and no I/O.  Raises ValueError when a
    program falls outside what the model has been verified on."""
    words, data = _C.compile_c(source, link_stdlib=True)
    parsed = _C.Compiler32()
    parsed.compile(source)
    if parsed.function_param_counts.get("main") != 0:
        raise ValueError("main() must take no parameters (no argc/argv prologue is serialised)")
    if data:
        raise ValueError("programs with a data segment are not supported (no initial-memory tokens)")
    code: List[isa.Instr] = []
    for w in words:
        op, imm = int(w) & 255, int(w) >> 8
        if op in _SLOT_OPS:                       # byte offsets -> slot units (the VM's contract)
            simm = imm if imm < (1 << 23) else imm - (1 << 24)
            if simm % _WORD:
                raise ValueError(f"unaligned {isa.NAMES.get(op)} immediate {simm}")
            code.append(isa.Instr(op, simm // _WORD))
        else:
            code.append(isa.Instr(op, imm & _MASK))
    io = sorted({isa.NAMES[i.op] for i in code if i.op in _IO_OPS})
    if io:
        raise ValueError(f"I/O and library opcodes are not wired: {io}")
    missing = sorted({i.op for i in code} - set(_M.OPS_WIRED))
    if missing:
        raise ValueError(f"opcodes not wired: {[isa.NAMES.get(o, o) for o in missing]}")
    if len(code) > MAX_INSTRUCTIONS:
        raise ValueError(f"{len(code)} instructions; instruction fetch is verified up to {MAX_INSTRUCTIONS}")
    return code


@contextlib.contextmanager
def forward_guard():
    """Fail if any forward receives inputs_embeds or a custom attention mask."""
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Model
    original = Qwen2Model.forward
    calls = {"n": 0}

    def guarded(self, input_ids=None, attention_mask=None, *args, **kwargs):
        calls["n"] += 1
        assert input_ids is not None, "input_ids must be given"
        assert kwargs.get("inputs_embeds") is None, "inputs_embeds is not allowed"
        assert attention_mask is None or bool(torch.all(attention_mask == 1)), \
            "a custom attention mask is not allowed"
        return original(self, input_ids=input_ids, attention_mask=attention_mask, *args, **kwargs)

    Qwen2Model.forward = guarded
    try:
        yield calls
    finally:
        Qwen2Model.forward = original


def run(model, code: List[isa.Instr], max_steps: int = 64) -> RunResult:
    """Serialise the program as prompt tokens and run the plain greedy loop."""
    prompt = _M.build_prompt(code)
    budget = FRAME * (max_steps + 1) + 1
    if len(prompt) + budget > MAX_POSITIONS:
        raise ValueError(f"prompt {len(prompt)} + {budget} generated tokens exceeds the "
                         f"{MAX_POSITIONS}-position context; long runs are not supported yet")
    with torch.no_grad():
        emitted, _n = _M.run_ar(model, prompt, budget)
    frames = []
    for i in range(0, len(emitted) - FRAME + 1, FRAME):
        if emitted[i] == _M.T_HALT:
            break
        frames.append(_M.decode_frame_ids(emitted[i:i + FRAME]))
    halted = _M.T_HALT in emitted
    return RunResult(frames=frames, halted=halted,
                     exit_code=(frames[-1]["AX"] if frames and halted else None),
                     emitted_tokens=len(emitted), emitted_ids=emitted)


def check(model, code: List[isa.Instr], max_steps: int = 64) -> dict:
    """Run, then compare every emitted frame with the independent byte-memory reference
    (which is evaluated after generation and never shown to the model)."""
    ref = _M.ref_steps(code, max_steps=max_steps)
    r = run(model, code, max_steps=max_steps)
    first_bad = None
    for k, (got, want) in enumerate(zip(r.frames, ref)):
        ok = (got["PC"] == want["pc"] and got["AX"] == want["ax"] and got["SP"] == want["sp"]
              and got["BP"] == want["bp"] and got["STK"] == want["stk"]
              and got["MEM"] == (1 if want["mrow"] else 0)
              and (not want["mrow"] or (got["MADDR"] == want["mrow"][0] & _MASK
                                        and got["MVAL"] == want["mrow"][1] & _MASK)))
        if not ok:
            first_bad = dict(step=k, got=got, want={k2: want[k2] for k2 in ("pc", "ax", "sp", "bp", "stk", "mrow")})
            break
    exact = first_bad is None and len(r.frames) == len(ref) and r.halted
    return dict(exact=exact, steps=len(ref), frames=len(r.frames), halted=r.halted,
                first_bad=first_bad, exit_code=r.exit_code)
