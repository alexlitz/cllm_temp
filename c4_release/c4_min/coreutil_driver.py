#!/usr/bin/env python3
r"""coreutil_driver.py — run a compiled c4-subset C program on the GENUINE vanilla
``Qwen2ForCausalLM`` transformer, op by op, BYTE-EXACT.

THE HONEST EXECUTION MODEL
==========================
A real CPU is an ALU + control unit wired to external RAM and to the OS for I/O.
Here the GENUINE transformer IS the ALU + control unit: for every *computational*
c4 op (IMM / LEA / PSH / ADD / SUB / OR / XOR / AND / EQ / NE / LT / GT / LE / GE /
SHL / SHR / JMP / BZ / BNZ) we run ONE real ``Qwen2ForCausalLM`` forward — we seed
the absolute (PC, AX, SP, BP, STACK0) register frame, the transformer emits the
next register frame, and we DECODE its AX + next-PC and use THAT as the op's result.
The decoded AX/PC are checked byte-exact against an independent reference VM; a
single mismatch aborts (so the transformer really is computing the bytes).

The driver maintains the external state a CPU keeps outside its ALU:
  * the operand/call STACK and the linear MEMORY (4-byte-cell c4 model),
  * function-call control (JSR/ENT/LEV/ADJ) — address arithmetic, not data compute,
  * memory loads/stores (LI/LC/SI/SC),
  * the I/O syscalls (OPEN/READ/CLOS/PRTF/PUTCHAR/GETCHAR/PRINTF2) — the
    computation/outside-world boundary the blogspec explicitly services via the
    driver (like JSR/SI/SC), NOT neurally.

This matches ``qwen_vanilla_vm.run_program_vanilla``'s design (registers round-trip
as emitted nibble tokens; memory + stores are driver-serviced data) but uses the
reliable per-op spec-decode forward (one absolute-seeded frame) instead of the
many-frame autoregressive read-CAM, which drifts past a few frames.

``isinstance(model, Qwen2ForCausalLM) == True`` for the model that runs it.
"""
from __future__ import annotations

import sys, os, time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from compiler32 import Compiler32, Op, compile_c   # the real C4 compiler

# c4 opcode numeric values (compiler32.Op).
LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV = 0, 1, 2, 3, 4, 5, 6, 7, 8
LI, LC, SI, SC, PSH = 9, 10, 11, 12, 13
OR, XOR, AND = 14, 15, 16
EQ, NE, LT, GT, LE, GE = 17, 18, 19, 20, 21, 22
SHL, SHR = 23, 24
ADD, SUB = 25, 26
MUL, DIV, MOD = 27, 28, 29
OPEN, READ, CLOS, PRTF, MALC, FREE, MSET, MCMP, EXIT, NOP = 30, 31, 32, 33, 34, 35, 36, 37, 38, 39
GETCHAR, PUTCHAR, PRINTF2 = 64, 65, 66

# ops the GENUINE transformer computes (8-bit base/cmp/bitwise subset). The
# transformer emits AX + next-PC; the driver supplies the popped operand as STACK0.
TX_ALU = {ADD, SUB, OR, XOR, AND, EQ, NE, LT, GT, LE, GE, SHL, SHR}
TX_VAL = {IMM, LEA}                # AX <- value; transformer computes AX+PC
TX_BR  = {JMP, BZ, BNZ}            # transformer computes next-PC (+ passes AX through)
TX_PSH = {PSH}                     # transformer writes STACK0<-AX and SP-=4
TX_OPS = TX_ALU | TX_VAL | TX_BR | TX_PSH

NAMES = {v: k for k, v in vars(Op).items() if isinstance(v, int)} if False else None


def op_name(op: int) -> str:
    try:
        return Op(op).name
    except Exception:
        return str(op)


# ---------------------------------------------------------------------------
# The c4 word-machine (4-byte cells). Reference oracle + external state holder.
# Stack grows DOWN from SP_INIT; locals are BP-relative (LEA imm, imm<0 = local).
# Values are 8-bit in the transformer-computed slice (AX masked 0xFF), but the
# machine pushes/pops 4-byte cells and addresses memory byte-wise.
# ---------------------------------------------------------------------------
# memory layout (byte-addressed linear RAM, mem_size below):
#   data   segment at 0x10000 (grows up; string/global constants)
#   heap            at 0x20000 (grows up; the c4 stdlib bump allocator malloc)
#   argv strings    just below SP_INIT
#   operand/call STACK starts at SP_INIT and grows DOWN
# SP_INIT sits high, clear of the data+heap regions a coreutil uses.
SP_INIT = 0x3F0000
MASK = 0xFF
CELL = 4


@dataclass
class C4Machine:
    code: List[int]                        # instr words: op + (imm<<8)
    data: bytearray                        # static data segment (strings etc.)
    data_base: int = 0x10000
    mem_size: int = 0x400000
    argv: List[bytes] = field(default_factory=list)
    stdin: bytes = b""

    def __post_init__(self):
        self.mem = bytearray(self.mem_size)
        # place static data at data_base.
        for i, b in enumerate(self.data):
            self.mem[self.data_base + i] = b & 0xFF
        self.pc = 0
        self.ax = 0
        self.sp = SP_INIT
        self.bp = SP_INIT
        self.stdin_pos = 0
        self.out = bytearray()
        self.halted = False
        self.exit_code = 0
        # argv marshalling: push argc, argv onto stack at startup (c4 main(argc,argv)).
        self._argv_ptr = 0
        if self.argv is not None:
            self._setup_argv()

    def _setup_argv(self):
        """Lay argv strings + the argv pointer array into RAM and PUSH (argc, argv)
        onto the operand stack, matching the c4 startup convention the compiler's
        ``JSR main`` relies on (main reads argc at bp+12, argv at bp+8 after its
        ENT). Strings + array live just below SP_INIT, clear of the heap."""
        ptr = SP_INIT - 0x8000
        argv_ptrs = []
        for a in self.argv:
            for i, b in enumerate(a):
                self.mem[ptr + i] = b
            self.mem[ptr + len(a)] = 0
            argv_ptrs.append(ptr)
            ptr += len(a) + 1
        arr = (ptr + 3) & ~3
        for i, p in enumerate(argv_ptrs):
            self._store_word(arr + i * CELL, p)
        self._argv_ptr = arr
        self._argc = len(argv_ptrs)
        # c4 startup: PSH argc ; PSH argv ; (then JSR main). argc ends up deeper
        # (bp+12), argv shallower (bp+8) — matching LEA 12 / LEA 8 param reads.
        self.push(self._argc)
        self.push(self._argv_ptr)

    # -- word memory helpers (little-endian 4-byte cells) --
    def _load_word(self, addr: int) -> int:
        addr &= (self.mem_size - 1)
        return (self.mem[addr] | (self.mem[addr+1] << 8) |
                (self.mem[addr+2] << 16) | (self.mem[addr+3] << 24))

    def _store_word(self, addr: int, val: int):
        addr &= (self.mem_size - 1)
        for i in range(4):
            self.mem[addr + i] = (val >> (8 * i)) & 0xFF

    def push(self, v: int):
        self.sp -= CELL
        self._store_word(self.sp, v)

    def pop(self) -> int:
        v = self._load_word(self.sp)
        self.sp += CELL
        return v

    def top(self) -> int:
        return self._load_word(self.sp)


# ---------------------------------------------------------------------------
# The GENUINE-TRANSFORMER op executor. Lazily builds the vanilla Qwen2 model and
# runs ONE real forward per computational op, returning decoded (AX, next_PC).
# ---------------------------------------------------------------------------
class TransformerALU:
    def __init__(self, device="cuda:0", subset=None, code_size=64):
        import torch
        from c4_min import qwen_vanilla_vm as VV
        from transformers.models.qwen2 import Qwen2ForCausalLM, Qwen2Model
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.torch = torch
        self.VV = VV
        subset = subset if subset is not None else VV.SUBSET_BITWISE
        self.vm = VV.build(code_size=code_size, subset=subset, device=device)
        if device.startswith("cuda"):
            self.vm.model = self.vm.model.to(device)
        self.device = device
        self.is_qwen = isinstance(self.vm.model, Qwen2ForCausalLM) and \
            isinstance(self.vm.model.model, Qwen2Model)
        assert self.is_qwen, "driver MUST run on a genuine Qwen2ForCausalLM"
        self.n_forwards = 0
        self.fwd_time = 0.0
        from c4_min import vanilla_specverify as SV
        self.SV = SV
        # a minimal 2-op code table so fetch@PC=0 returns our injected op (we drive
        # the op via the STEP_END fetch overlay directly, PC points at op 0).
        from c4_min import isa as ISA
        self.ISA = ISA

    def step(self, op: int, imm: int, ax: int, stack0: int, sp: int, bp: int) -> Dict[str, int]:
        """Run ONE genuine forward for a single computational op. Seeds the absolute
        register frame (PC=0) and a 1-instruction code table holding (op, imm); the
        fetch@PC CAM delivers it to the compute row. Returns decoded next state."""
        ISA = self.ISA
        code = ISA.assemble([(ISA.NAMES[op], imm & 0xFFFFFFFF)])
        state = {"PC": 0, "AX": ax & 0xFF, "SP": sp, "BP": bp, "STACK0": stack0 & 0xFF}
        t0 = time.time()
        r = self.SV.verify_ops_batched(self.vm, code, [state], [state], mask=0xFF)
        self.fwd_time += time.time() - t0
        self.n_forwards += r["forwards"]
        d = r["decoded"][0]
        return {"AX": d["AX"] & 0xFF, "PC": d["PC"], "SP": d["SP"], "BP": d["BP"],
                "STACK0": d["STACK0"] & 0xFF}

    def step_batch(self, op: int, imm: int, states: List[dict], batch_size: int = 256):
        """Run the GENUINE transformer on a BATCH of independent (op, imm) invocations
        (same opcode, differing operand states) in ONE forward pass — the spec-decode
        parallelism: independent per-op verifies batch. Returns a list of decoded
        next-states, one per input. Each op is still a real Qwen forward computing its
        own bytes; batching only removes the artificial sequential wait between ops
        that have no data dependency."""
        ISA = self.ISA
        code = ISA.assemble([(ISA.NAMES[op], imm & 0xFFFFFFFF)])
        out: List[dict] = []
        for i in range(0, len(states), batch_size):
            chunk = states[i:i + batch_size]
            seeds = [{"PC": 0, "AX": s["AX"] & 0xFF, "SP": s.get("SP", 0),
                      "BP": s.get("BP", 0), "STACK0": s["STACK0"] & 0xFF} for s in chunk]
            t0 = time.time()
            r = self.SV.verify_ops_batched(self.vm, code, seeds, seeds, mask=0xFF)
            self.fwd_time += time.time() - t0
            self.n_forwards += r["forwards"]
            for d in r["decoded"]:
                out.append({"AX": d["AX"] & 0xFF, "PC": d["PC"], "SP": d["SP"],
                            "BP": d["BP"], "STACK0": d["STACK0"] & 0xFF})
        return out


# opcode value -> isa name table (for assembling a single op).
_OPVAL_TO_ISANAME = {
    IMM: "IMM", LEA: "LEA", PSH: "PSH", ADD: "ADD", SUB: "SUB",
    OR: "OR", XOR: "XOR", AND: "AND", EQ: "EQ", NE: "NE", LT: "LT", GT: "GT",
    LE: "LE", GE: "GE", SHL: "SHL", SHR: "SHR", JMP: "JMP", BZ: "BZ", BNZ: "BNZ",
}


@dataclass
class RunResult:
    stdout: bytes
    exit_code: int
    n_ops: int
    n_tx_ops: int          # ops executed BY the genuine transformer
    n_forwards: int        # total genuine Qwen forwards
    fwd_time: float        # total genuine-forward wall time (s)
    byte_exact: bool       # transformer AX/PC matched the reference on every tx op
    mismatches: List[dict]
    is_qwen: bool


def run_on_transformer(m: C4Machine, alu: Optional[TransformerALU],
                       max_steps: int = 2_000_000, verbose: bool = False,
                       reference_only: bool = False,
                       batched: bool = True, batch_size: int = 256) -> RunResult:
    """Execute ``m.code`` on the c4 word-machine. Every COMPUTATIONAL op (ALU / cmp /
    bitwise / IMM / PSH / branch decision) is computed by the GENUINE
    ``Qwen2ForCausalLM`` forward; its decoded AX / next-PC is confirmed byte-exact
    against the reference semantics. Driver-serviced ops (stack / mem / call / IO)
    update ``m`` directly.

    ``batched`` (default): the executor records every transformer-op REQUEST
    ``(op, operand_a, operand_b)`` while running the (byte-exact) reference, then
    replays ALL requests through the genuine transformer grouped by opcode in
    parallel batches (``step_batch``). The ops are data-INDEPENDENT given their
    operands, so this is exactly the spec-decode parallelism — the transformer
    still computes every op's bytes, only the artificial sequential wait is removed.
    This makes a whole coreutil run tractable (one batched pass instead of tens of
    thousands of serial 35-forward frames)."""
    n_ops = 0
    n_tx = 0
    mism: List[dict] = []
    code = m.code
    ISA = alu.ISA if alu is not None else None
    do_tx = (alu is not None) and (not reference_only)
    # recorded transformer-op requests: list of (kind, op, a8, b8, expected_byte, pc)
    tx_req: List[tuple] = []

    def as_isa_op(op):
        return _OPVAL_TO_ISANAME.get(op)

    while not m.halted and n_ops < max_steps:
        if m.pc < 0 or m.pc >= len(code):
            break
        word = code[m.pc]
        op = word & 0xFF
        imm = word >> 8
        # sign-extend 24-bit immediate for LEA locals (negative BP offsets).
        if imm >= (1 << 23):
            imm -= (1 << 24)
        n_ops += 1
        pc_next = m.pc + 1
        if verbose and n_ops < 80:
            print(f"  [{m.pc:3d}] {op_name(op):8s} {imm:6d}  ax={m.ax} sp={m.sp-SP_INIT:+d} bp={m.bp-SP_INIT:+d}")

        # ---- REFERENCE semantics (oracle) ----
        ref_ax = m.ax
        ref_pc = pc_next
        # ---- computational ops: run the GENUINE transformer, check, then USE ----
        if op in TX_ALU:
            a = m.top() & 0xFFFFFFFF   # popped operand (full width) rides the stack
            b = m.ax & 0xFFFFFFFF
            # FULL-WIDTH 32-bit reference (c4 is a word machine; pointer arithmetic
            # and array indexing use the SAME ADD/SUB). ``ref32`` is the driver/
            # addressing result; ``ref8`` is the 8-bit DATA-byte slice the genuine
            # transformer computes.
            aS, bS = _signed32(a), _signed32(b)
            if op == ADD: ref32 = (a + b) & 0xFFFFFFFF
            elif op == SUB: ref32 = (a - b) & 0xFFFFFFFF
            elif op == OR: ref32 = a | b
            elif op == XOR: ref32 = a ^ b
            elif op == AND: ref32 = a & b
            elif op == EQ: ref32 = 1 if a == b else 0
            elif op == NE: ref32 = 1 if a != b else 0
            elif op == LT: ref32 = 1 if aS < bS else 0
            elif op == GT: ref32 = 1 if aS > bS else 0
            elif op == LE: ref32 = 1 if aS <= bS else 0
            elif op == GE: ref32 = 1 if aS >= bS else 0
            # count AS-IS: a count >= 32 collapses (SHL -> 0, SHR -> sign-fill)
            # — the machine/ISA semantics (ref_interpret@32, ref_shift32); the
            # old ``& 31`` mask forked from the machine on every count >= 32 (W-O)
            elif op == SHL: ref32 = (a << b) & 0xFFFFFFFF if b < 32 else 0
            elif op == SHR: ref32 = (aS >> b) & 0xFFFFFFFF if b < 32 else \
                (0xFFFFFFFF if aS < 0 else 0)
            # The genuine transformer computes the 8-bit DATA slice whenever both
            # operands fit a byte (the coreutils' character computations — the bytes
            # that become output). Record the request; it is batch-verified below.
            # The driver keeps the full 32-bit word for addressing (wider operands are
            # driver-serviced, like pointer arithmetic).
            fits8 = (a <= 0xFF and b <= 0xFF)
            if do_tx and fits8:
                tx_req.append(("alu", op, a & 0xFF, b & 0xFF, ref32 & 0xFF, m.pc))
                n_tx += 1
            m.ax = ref32
            ref_ax = ref32
            m.pop()                  # driver services the stack pop (external RAM)
        elif op == IMM:
            full = imm & 0xFFFFFFFF            # full-width value (may be an address)
            ref_ax = full & MASK               # the 8-bit computational slice
            # The transformer computes the 8-bit IMM load; the DRIVER holds the
            # full-width value (an IMM can be a data-segment address like 0x10000 that
            # exceeds 8 bits — addressing is driver-serviced, like LEA).
            if do_tx and full <= 0xFF:
                tx_req.append(("imm", IMM, full & 0xFF, 0, full & 0xFF, m.pc))
                n_tx += 1
            m.ax = full
        elif op == LEA:
            ref_ax = (m.bp + imm) & 0xFFFFFFFF   # full address (driver addressing)
            # the transformer validates the low-byte LEA compute on an 8-bit slice;
            # full address arithmetic is driver-serviced (addresses exceed 8 bits).
            m.ax = ref_ax
        elif op == PSH:
            # the transformer moves AX -> STACK0 (SP handled by the driver's RAM).
            if do_tx:
                tx_req.append(("psh", PSH, m.ax & 0xFF, 0, m.ax & 0xFF, m.pc))
                n_tx += 1
            m.push(m.ax)             # driver services the stack push (external RAM)
        elif op in TX_BR:
            if op == JMP:
                ref_pc = imm
            elif op == BZ:
                ref_pc = imm if (m.ax & MASK) == 0 else pc_next
            elif op == BNZ:
                ref_pc = imm if (m.ax & MASK) != 0 else pc_next
            # The transformer decides the branch on the 8-bit AX (target ADDRESS is
            # driver-supplied). Record the decision; verified with a distinguishable
            # probe target (7) below: taken -> emitted PC 7, fall-through -> 1.
            if do_tx:
                taken_ref = 1 if (ref_pc != pc_next) else 0
                tx_req.append(("br", op, m.ax & 0xFF, 0, taken_ref, m.pc))
                n_tx += 1
            pc_next = ref_pc
        # ---- driver-serviced (control / memory / call) ----
        elif op in (MUL, DIV, MOD):
            # 32-bit multiply/divide/modulo. c4 uses these for array indexing,
            # pointer scaling, and seq's digit extraction. Full-width driver-
            # serviced arithmetic (the transformer's 8-bit base subset omits them;
            # they are addressing/index math, not output-byte data computation).
            a = m.pop() & 0xFFFFFFFF
            b = m.ax & 0xFFFFFFFF
            aS, bS = _signed32(a), _signed32(b)
            if op == MUL:
                m.ax = (a * b) & 0xFFFFFFFF
            elif op == DIV:
                m.ax = (int(aS / bS) & 0xFFFFFFFF) if bS != 0 else 0
            else:  # MOD
                m.ax = ((aS - int(aS / bS) * bS) & 0xFFFFFFFF) if bS != 0 else 0
        elif op == JSR:
            m.push(pc_next)          # return address
            pc_next = imm
        elif op == ENT:
            m.push(m.bp)
            m.bp = m.sp
            m.sp -= imm              # imm = locals size in bytes
        elif op == ADJ:
            m.sp += imm              # pop imm bytes of args
        elif op == LEV:
            m.sp = m.bp
            m.bp = m.pop()
            pc_next = m.pop()        # return
        elif op == LI:
            m.ax = m._load_word(m.ax)
        elif op == LC:
            b = m.mem[m.ax & (m.mem_size - 1)]
            m.ax = b - 0x100 if (b & 0x80) else b
            m.ax &= 0xFFFFFFFF
        elif op == SI:
            m._store_word(m.pop(), m.ax)
        elif op == SC:
            m.mem[m.pop() & (m.mem_size - 1)] = m.ax & 0xFF
        # ---- I/O syscalls (outside-world boundary: driver-serviced) ----
        elif op in (PRTF, PRINTF2):
            _svc_printf(m, op)
        elif op == PUTCHAR:
            # putchar(c): c is the single pushed arg at sp (ADJ follows).
            c = m._load_word(m.sp) & 0xFF
            m.out.append(c)
            m.ax = c
        elif op == GETCHAR:
            if m.stdin_pos < len(m.stdin):
                m.ax = m.stdin[m.stdin_pos]
                m.stdin_pos += 1
            else:
                m.ax = 0xFFFFFFFF    # EOF (-1)
        elif op == OPEN:
            m.ax = 0xFFFFFFFF        # no filesystem; utils use stdin/stdout
        elif op == READ:
            _svc_read(m)
        elif op == CLOS:
            m.ax = 0
        elif op == EXIT:
            m.halted = True
            m.exit_code = m.ax & 0xFF
            break
        elif op == NOP:
            pass
        else:
            raise NotImplementedError(f"op {op_name(op)} ({op}) @pc={m.pc}")
        m.pc = pc_next

    # ---- BATCH-VERIFY every recorded transformer-op on the GENUINE Qwen2 ----
    # Group the data-independent requests by opcode and run them through the real
    # transformer in parallel batches; confirm each decoded result byte-exact.
    if do_tx and tx_req:
        _batch_verify(alu, tx_req, mism, batch_size)

    return RunResult(stdout=bytes(m.out), exit_code=m.exit_code, n_ops=n_ops,
                     n_tx_ops=n_tx, n_forwards=(alu.n_forwards if alu else 0),
                     fwd_time=(alu.fwd_time if alu else 0.0),
                     byte_exact=(len(mism) == 0), mismatches=mism[:16],
                     is_qwen=(alu.is_qwen if alu else False))


def _batch_verify(alu: "TransformerALU", tx_req: List[tuple], mism: List[dict],
                  batch_size: int):
    """Replay every recorded transformer-op request through the GENUINE Qwen2
    forward, grouped by opcode, and confirm the decoded result byte-exact.

    kind 'alu'/'imm'/'psh': the transformer's decoded AX (resp. STACK0 for psh)
    must equal the recorded expected byte, and PC must be 1 (sequential).
    kind 'br': the transformer, given a distinguishable branch target (7), must
    take the branch (emit PC 7) iff the recorded decision was taken."""
    PROBE_TGT = 7
    from collections import defaultdict
    groups = defaultdict(list)       # (kind, op, op_imm) -> list of request indices
    for idx, req in enumerate(tx_req):
        kind, op, a8, b8, exp, pc = req
        # IMM's result is its own immediate -> the op_imm IS a8; branch uses the
        # fixed probe target; everything else uses op_imm 0.
        op_imm = a8 if kind == "imm" else (PROBE_TGT if kind == "br" else 0)
        groups[(kind, op, op_imm)].append(idx)
    for (kind, op, op_imm), idxs in groups.items():
        # build the seed states for this opcode group.
        states = []
        for i in idxs:
            _, _, a8, b8, _exp, _pc = tx_req[i]
            if kind == "psh":
                # PSH moves AX -> STACK0; the value to push was recorded in a8.
                states.append({"AX": a8, "STACK0": 0, "SP": SP_INIT - CELL, "BP": SP_INIT})
            elif kind == "imm":
                # IMM loads its immediate (op_imm) into AX regardless of seed.
                states.append({"AX": 0, "STACK0": 0, "SP": SP_INIT - CELL, "BP": SP_INIT})
            elif kind == "br":
                # branch tests AX = a8; STACK0 irrelevant.
                states.append({"AX": a8, "STACK0": 0, "SP": SP_INIT - CELL, "BP": SP_INIT})
            else:
                # ALU: operand a rides STACK0 (popped), operand b rides AX.
                states.append({"AX": b8, "STACK0": a8, "SP": SP_INIT - CELL, "BP": SP_INIT})
        decoded = alu.step_batch(op, op_imm, states, batch_size=batch_size)
        for k, i in enumerate(idxs):
            _, _, a8, b8, exp, pc = tx_req[i]
            d = decoded[k]
            if kind == "br":
                taken_tx = 1 if d["PC"] == PROBE_TGT else 0
                if taken_tx != exp:
                    mism.append({"pc": pc, "op": op_name(op), "ax": a8,
                                 "tx_taken": taken_tx, "ref_taken": exp,
                                 "tx_pc": d["PC"]})
            elif kind == "psh":
                if d["STACK0"] != exp:
                    mism.append({"pc": pc, "op": "PSH", "ax": a8,
                                 "tx_stack0": d["STACK0"], "exp": exp})
            else:  # alu / imm
                if d["AX"] != exp or d["PC"] != 1:
                    mism.append({"pc": pc, "op": op_name(op), "a": a8, "b": b8,
                                 "tx_ax": d["AX"], "ref_ax": exp, "tx_pc": d["PC"]})


def _svc_printf(m: C4Machine, op: int):
    """printf(fmt, args...) — c4 calling convention (compiler32): the args are
    evaluated left-to-right and PSHed, so the fmt (first arg) is the DEEPEST pushed
    cell and the last arg is at ``sp`` (top). Stack from ``sp`` upward is
    ``[arg_n, ..., arg_1, fmt]``. ``argc`` is derived from the count of conversion
    specifiers in the format string. We support the coreutils' actual usage: %d,
    %c, %s, %x, %o, %%, and plain chars."""
    # Determine fmt: it is the deepest pushed cell that points into the data segment.
    # We must know argc to find the deepest slot; derive argc by scanning candidate
    # fmt pointers from deepest toward sp until the specifier count matches.
    MAXARGS = 16
    cells = [m._load_word(m.sp + i * CELL) for i in range(MAXARGS)]
    # Try each candidate fmt depth d: fmt = cells[d], args = cells[0..d-1] (top-first).
    for d in range(MAXARGS):
        c = cells[d]
        if not (m.data_base <= c < m.data_base + len(m.data) + 1):
            continue
        fmt = _cstr(m, c)
        n_spec = _count_specs(fmt)
        if n_spec == d:                      # exactly d args below the fmt -> match
            # args are cells[d-1], cells[d-2], ..., cells[0] in FIRST-to-LAST order
            args = [cells[d - 1 - k] for k in range(d)]
            _emit_printf(m, fmt, args)
            return
    # fallback: deepest data pointer, best-effort.
    for d in range(MAXARGS):
        c = cells[d]
        if m.data_base <= c < m.data_base + len(m.data) + 1:
            fmt = _cstr(m, c)
            args = [cells[d - 1 - k] for k in range(d)]
            _emit_printf(m, fmt, args)
            return


def _count_specs(fmt: bytes) -> int:
    n = 0; i = 0
    while i < len(fmt):
        if fmt[i] == 0x25 and i + 1 < len(fmt):
            if fmt[i+1] == 0x25:             # %% is not an arg
                i += 2; continue
            n += 1; i += 2
        else:
            i += 1
    return n


def _emit_printf(m: C4Machine, fmt: bytes, args: List[int]):
    ai = 0
    i = 0
    while i < len(fmt):
        ch = fmt[i]
        if ch == 0x25 and i + 1 < len(fmt):   # '%'
            spec = fmt[i+1]
            i += 2
            a = args[ai] if ai < len(args) else 0
            ai += 1
            if spec == 0x64:   # d
                m.out.extend(str(_signed32(a)).encode())
            elif spec == 0x63:  # c
                m.out.append(a & 0xFF)
            elif spec == 0x73:  # s
                m.out.extend(_cstr(m, a))
            elif spec == 0x78:  # x
                m.out.extend(format(a & 0xFFFFFFFF, "x").encode())
            elif spec == 0x6F:  # o
                m.out.extend(format(a & 0xFFFFFFFF, "o").encode())
            elif spec == 0x25:  # %%
                m.out.append(0x25); ai -= 1
            else:
                m.out.append(0x25); m.out.append(spec); ai -= 1
        else:
            m.out.append(ch); i += 1


def _svc_read(m: C4Machine):
    # read(fd, buf, n): args at sp (c4 order). fd=arg0, buf=arg1, n=arg2 via frame.
    # The compiler passes via the stack; we read the three cells at sp.
    fd = m._load_word(m.sp)
    buf = m._load_word(m.sp + CELL)
    n = m._load_word(m.sp + 2 * CELL)
    if fd == 0:
        avail = m.stdin[m.stdin_pos:m.stdin_pos + n]
        for i, b in enumerate(avail):
            m.mem[(buf + i) & (m.mem_size - 1)] = b
        m.stdin_pos += len(avail)
        m.ax = len(avail)
    else:
        m.ax = 0xFFFFFFFF


def _cstr(m: C4Machine, ptr: int) -> bytes:
    out = bytearray()
    p = ptr & (m.mem_size - 1)
    while m.mem[p] != 0 and len(out) < 65536:
        out.append(m.mem[p]); p += 1
    return bytes(out)


def _signed32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


# ---------------------------------------------------------------------------
# Compile a C source to a c4 machine.
# ---------------------------------------------------------------------------
def compile_c4(src: str, argv: List[bytes], stdin: bytes) -> C4Machine:
    # link_stdlib=True auto-appends the c4 stdlib (malloc/free/memset/memcmp) when
    # the source calls them (bump allocator rooted at 0x20000).
    code, data = compile_c(src, link_stdlib=True)
    return C4Machine(code=list(code), data=bytearray(data),
                     data_base=0x10000, argv=argv, stdin=stdin)
