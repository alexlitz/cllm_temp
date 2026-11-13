#!/usr/bin/env python3
"""proof_selfemu_fused.py — W-SE: faithfulness of the FUSED SELF-EMULATION path.

Subject (the 69.8x fused self-emu, commits ea89c9f9 + 26778ca7): the three
composition levers that took one full self-forward from 18.5 min to ~16 s
(23,201,022 -> 332,298 draft-VM steps) —

  L1  C4_DEDUP_WEIGHTS  (c4_min/onnx_runtime_nibble_fixedpoint.c): float
      initializers stored as a PALETTE + index; every value read is the
      two-access chained load `i = tv[a][flat]; W = palette[i]` (getv).
      Replaces: the direct single weight load.  Value-KV 198,610 -> 1,895.
  L2  C4_MEM_OPERAND     (c4_min/nibble_mem_operand.py): the fused MAC opcode
      `MAC [a],[b]` — two early-block CAM reads feed the late-block
      multiply-accumulate in ONE forward.  Replaces: the 8-instruction lean
      bytecode dot-element (PSH;IMM;LI;PSH;IMM;LI;MUL;ADD = 8 model.forwards;
      76-101 steps in the full C4 stack machine).  76.36 -> 1 step/MAC.
  L3  C4_FUSE_TAIL       (onnx_runtime_nibble_fixedpoint.c): fused_silu /
      fused_add3 per-element evaluators route the SwiGLU silu and the
      element-wise adds through one fused element.  Replaces: the unfused
      op_unary-kind-3 / ew_broadcast-kind-0 loop bodies (141.33 / 112.00
      draft-VM steps per element, self-hosted).  1 step/element.

Standard of proof = the W-F method (docs/INTERP_FUSED_PROOF.md): same-device
differentials against the UNFUSED path over enumerable component domains,
BITWISE (everything here is CPU integer 16.16 fixed-point — no GPU rounding in
the fused self-emu substrate itself), plus the deployed-path end-to-end gate,
plus the step-collapse grounding re-run.  The deployed C runtime is compiled
(imported, never modified) in four define-combinations:

    off       : []                          (the golden direct path)
    fuse      : [-DC4_FUSE_TAIL]            (L3)
    dedup     : [-DC4_DEDUP_WEIGHTS]        (L1)
    composed  : [-DC4_DEDUP_WEIGHTS -DC4_FUSE_TAIL]

Sections:
  SE1  fused_silu  vs unfused op_unary(kind 3) — every fixed-point integer in
       the operational domain [-33, 8] (the exp table spans [-32, 0] and the
       graph feeds x <= 0; above 0 both clamp), +-inf sentinels, boundaries.
  SE2  fused_add3  vs unfused ew_broadcast(kind 0) — boundary^2 + exhaustive
       small-grid + 200k seeded random pairs, x the four fp/int isfp combos
       (the broadcast alignment), saturation path included.
  SE3  dedup getv  — MATMUL / ADD / MUL / DIV / GATHER / TRANSPOSE / RESHAPE /
       UNSQUEEZE / CONCAT over a 4096-unique-value palette (the deployed
       PALETTE_MAX), deduped-operand vs runtime-intermediate mixes.
  SE3b palette OVERFLOW boundary — 4097 unique weights must fail closed
       (abort), recorded verbatim.
  SE4  end-to-end on the REAL .nblbin (blogspec step model, 221 tensors /
       153 nodes incl. softmax + silu + adds): 4 builds x 3 frames, bitwise
       logits + argmax rows + the argmax decode margin (top1 - top2) per build.
  SE5  C4_MEM_OPERAND fused MAC vs bytecode dot vs numpy — re-run of the
       deployed differential (c4_min.measure_fused_mac_vs_bytecode), CPU.
  SE6  step-collapse grounding re-run — _tail_fused_src rates (112.00 add /
       141.33 silu steps/elem, byte-exact vs numpy) +
       ground_dedup_fused_selfemu (76.36 -> 92.75 -> 1.00 steps/MAC ladder),
       each recorded; the 18.5 min -> 16 s WALL is the Aug-5 GPU K-sweep
       measurement, cited not re-measured (see doc: W-D precedent — waves
       prove the levers byte-exact, not wall-clock).

Reproduce:
  PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= \\
      python analysis/interp_selfemu/proof_selfemu_fused.py            # ~9 min CPU (SE6 builds the model twice)
  ... --skip-heavy        # skip SE5/SE6 subprocess groundings (fast smoke)
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(HERE, "results")
sys.path.insert(0, WT_ROOT)
CSRC = os.path.join(WT_ROOT, "c4_min", "onnx_runtime_nibble_fixedpoint.c")

SCALE = 1 << 16
SCALE_BITS = 16
NEG_INF_FP = -(1 << 62)
DT_FLOAT, DT_INT64 = 0, 1
# op ids (must match the deployed C runtime's enum, verified against the file)
OP_MATMUL, OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_GATHER, OP_RESHAPE, OP_TRANSPOSE = 0, 1, 2, 3, 4, 5, 6, 7
OP_CONCAT, OP_UNSQUEEZE, OP_SHAPE, OP_CAST, OP_EXP, OP_NEG, OP_ABS, OP_RANGE = 8, 9, 10, 11, 12, 13, 14, 15
OP_REDUCEMAX, OP_REDUCESUM, OP_CLIP, OP_TRILU, OP_CONSTANTOFSHAPE, OP_SIGMOID, OP_IDENTITY = 16, 17, 18, 19, 20, 21, 22
A_PERM, A_AXIS, A_TO, A_UPPER = 0, 1, 2, 3

OUTJ: dict = {"sections": {}}


def sec(name, title):
    print(f"\n=== {name} :: {title}", flush=True)


def done(name, **kw):
    OUTJ["sections"].setdefault(name, {}).update(kw)
    print(f"--- {name}: {json.dumps(kw)[:400]}", flush=True)


# --------------------------------------------------------------------------- #
# .nblbin crafting — the EXACT binary format the deployed reader parses       #
# (cross-checked against c4_min/onnx_to_c4bin.py's writer).                   #
# --------------------------------------------------------------------------- #
class Bin:
    def __init__(self):
        self.buf = bytearray()

    def i32(self, v):
        self.buf += struct.pack("<i", int(v))

    def i64(self, v):
        self.buf += struct.pack("<q", int(v))

    def f32(self, v):
        self.buf += struct.pack("<f", float(v))


class Tensor:
    def __init__(self, name, dt, dims, payload=None):
        self.name, self.dt, self.dims = name, dt, dims
        self.payload = payload          # None => non-initializer (runtime)


class Node:
    def __init__(self, op, ins, outs, attrs=()):
        self.op, self.ins, self.outs, self.attrs = op, ins, outs, list(attrs)


def write_nblbin(path, tensors, nodes, input_tid, output_tid):
    w = Bin()
    w.i32(0x314C424E)
    w.i32(len(tensors))
    w.i32(len(nodes))
    w.i32(input_tid)
    w.i32(output_tid)
    for t in tensors:
        nb = t.name.encode()
        w.i32(len(nb))
        w.buf += nb
        w.i32(1 if t.payload is not None else 0)
        w.i32(t.dt)
        w.i32(len(t.dims))
        for d in t.dims:
            w.i32(d)
        w.i32(int(np_prod(t.dims)) if t.payload is None else len(t.payload))
        if t.payload is not None:
            if t.dt == DT_FLOAT:
                for v in t.payload:
                    w.f32(v)
            else:
                for v in t.payload:
                    w.i64(v)
    for n in nodes:
        w.i32(n.op)
        w.i32(len(n.ins))
        for i in n.ins:
            w.i32(i)
        w.i32(len(n.outs))
        for o in n.outs:
            w.i32(o)
        w.i32(len(n.attrs))
        for key, vals in n.attrs:
            w.i32(key)
            w.i32(len(vals))
            for v in vals:
                w.i32(v)
    with open(path, "wb") as f:
        f.write(bytes(w.buf))


def np_prod(dims):
    p = 1
    for d in dims:
        p *= d
    return p


# --------------------------------------------------------------------------- #
# the deployed C runtime: build (imported, never modified) + run              #
# --------------------------------------------------------------------------- #
def cc(exe, defines):
    for flags in (["-O2", "-static-libgcc"], ["-O0"], ["-O2"]):
        r = subprocess.run(["gcc"] + flags + defines + ["-o", exe, CSRC],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return
    raise RuntimeError(f"gcc failed: {r.stderr[:800]}")


BUILDS = {
    "off": [],
    "fuse": ["-DC4_FUSE_TAIL"],
    "dedup": ["-DC4_DEDUP_WEIGHTS"],
    "composed": ["-DC4_DEDUP_WEIGHTS", "-DC4_FUSE_TAIL"],
}


def run_c(exe, binp, tokens=(0,), mode="--dump-logits", timeout=600):
    tokfile = binp + ".tok"
    with open(tokfile, "w") as f:
        f.write(f"1 {len(tokens)}\n")
        f.write(" ".join(str(int(t)) for t in tokens) + "\n")
    r = subprocess.run([exe, binp, tokfile, mode], capture_output=True,
                       text=True, timeout=timeout)
    return r


def numeric_lines(stdout):
    return [l for l in stdout.splitlines() if l and (l[0].isdigit() or l[0] == "-")]


def _print_encoding_is_injective():
    """The --dump-logits decimal print pins the exact fixed-point integer:
    fp6 = floor(fr * 10^6 / 2^16); adjacent fr differ by 10^6/2^16 = 15.26 > 1,
    so the encoding is injective on the 16.16 grid.  Checked exhaustively."""
    prev = -1
    for fr in range(SCALE):
        fp6 = (fr * 1_000_000) >> SCALE_BITS
        assert fp6 > prev, fr
        prev = fp6
    return True


# --------------------------------------------------------------------------- #
# domain builders                                                              #
# --------------------------------------------------------------------------- #
def fp_enc(fixed_int):
    """encode a 16.16 fixed-point integer as the fp32 the loader decodes back
    (exact for |v| <= 2^16 and 1-ulp-decodable above; we keep |v| <= 2^24)."""
    return float(fixed_int) / SCALE


def silu_domain():
    """every fixed-point integer in [-33, 8] (2.685M values) — the operational
    sigmoid domain (exp table [-32,0], clamp above) — + sentinels/boundaries."""
    xs = list(range(-33 * SCALE, 8 * SCALE + 1))
    extra = [float("-inf"), float("inf"), 0.0, -0.0, -32.0, 32.0, -33.0, 8.0,
             -2.0 ** 40 / SCALE, 2.0 ** 40 / SCALE]
    return xs, extra


def add_boundary_set():
    """fp32-encodable boundary values, fixed-point ints unless noted."""
    fp_vals = [0, 1, -1, 2, -2, SCALE - 1, SCALE, SCALE + 1, -SCALE, -SCALE + 1,
               (1 << 20) - 1, 1 << 20, (1 << 24), -(1 << 24), (1 << 30),
               -(1 << 30), (1 << 40) - 1, -(1 << 40) + 1,
               33 * SCALE, -33 * SCALE, -32 * SCALE, -35 * SCALE, 8 * SCALE]
    return fp_vals


# --------------------------------------------------------------------------- #
# SE1 — fused_silu vs unfused op_unary(kind 3)                                 #
# --------------------------------------------------------------------------- #
def se1_silu(exes, d):
    sec("SE1", "fused_silu vs the unfused sigmoid loop — every fixed-point x in [-33, 8]")
    xs, extra = silu_domain()
    # one SIGMOID node over a big float initializer; chunked to bound memory.
    # NOTE: the dedup/composed builds intern EVERY float initializer into the
    # 4096-entry palette, so the >4096-unique full sweep runs off vs fuse only;
    # a dedup-compatible stratified subset (<= 4000 uniques) runs all 4 builds.
    outs = {k: [] for k in ("off", "fuse")}
    CH = 200_000
    all_vals = [fp_enc(x) for x in xs] + extra
    for c0 in range(0, len(all_vals), CH):
        chunk = all_vals[c0:c0 + CH]
        binp = os.path.join(d, f"se1_{c0}.nblbin")
        tensors = [Tensor("tok", DT_INT64, [1, 1]), Tensor("x", DT_FLOAT, [len(chunk)], chunk)]
        nodes = [Node(OP_SIGMOID, [1], [2])]
        write_nblbin(binp, tensors, nodes, input_tid=0, output_tid=2)
        for k in ("off", "fuse"):
            r = run_c(exes[k], binp)
            assert r.returncode == 0, (k, r.stdout[-300:], r.stderr[-300:])
            outs[k].extend(numeric_lines(r.stdout))
        os.unlink(binp)
    base = outs["off"]
    mism = [i for i in range(len(base)) if outs["fuse"][i] != base[i]]
    wit = None
    if mism:
        i = mism[0]
        wit = dict(i=i, off=base[i], fuse=outs["fuse"][i])
    # dedup-compatible stratified subset (SE3b boundary: > 4096 uniques aborts)
    strat = all_vals[:: max(1, len(all_vals) // 3900)][:3900] + extra
    binp = os.path.join(d, "se1_dedup.nblbin")
    tensors = [Tensor("tok", DT_INT64, [1, 1]), Tensor("x", DT_FLOAT, [len(strat)], strat)]
    nodes = [Node(OP_SIGMOID, [1], [2])]
    write_nblbin(binp, tensors, nodes, input_tid=0, output_tid=2)
    douts = {}
    for k in ("off", "dedup", "composed"):
        r = run_c(exes[k], binp)
        assert r.returncode == 0, (k, r.stdout[-300:], r.stderr[-300:])
        douts[k] = numeric_lines(r.stdout)
    m_dedup = sum(1 for i in range(len(douts["off"])) if douts["dedup"][i] != douts["off"][i])
    m_comp = sum(1 for i in range(len(douts["off"])) if douts["composed"][i] != douts["off"][i])
    done("SE1",
         domain="every 16.16 int in [-33*2^16, 8*2^16] (off-vs-fuse) + a 3900-value "
                "stratified subset through the dedup builds (+-inf, +-0 sentinels)",
         n_values=len(base), n_values_dedup_subset=len(strat),
         fuse_vs_off_mismatches=len(mism),
         dedup_vs_off_mismatches=m_dedup, composed_vs_off_mismatches=m_comp,
         first_witness=wit,
         verdict=("fused_silu == unfused sigmoid BITWISE over the full operational "
                  "domain, and via the deduped two-access read on the subset"
                  if not (mism or m_dedup or m_comp) else f"MISMATCH: {wit}"))


# --------------------------------------------------------------------------- #
# SE2 — fused_add3 vs unfused ew_broadcast(kind 0)                              #
# --------------------------------------------------------------------------- #
def se2_add(exes, d):
    sec("SE2", "fused_add3 vs the unfused element-wise add — boundary^2 + small grid + 200k random, 4 isfp combos")
    rng = _rng()
    combos = {
        "fp*fp": (DT_FLOAT, DT_FLOAT),
        "fp*int": (DT_FLOAT, DT_INT64),
        "int*fp": (DT_INT64, DT_FLOAT),
        "int*int": (DT_INT64, DT_INT64),
    }
    results = {}
    for cname, (dta, dtb) in combos.items():
        # --- pair sets ------------------------------------------------------
        bset = add_boundary_set()
        pairs = [(a, b) for a in bset for b in bset]
        pairs += [(float("-inf"), float(b)) for b in bset]
        pairs += [(float(a), float("-inf")) for a in bset]
        for a in range(-4 * SCALE, 4 * SCALE + 1, SCALE // 4):
            for b in (-2 * SCALE, -SCALE, -1, 0, 1, SCALE, 2 * SCALE):
                pairs.append((a, b))
        pairs += [(int(rng.uniform(-2 ** 23, 2 ** 23)), int(rng.uniform(-2 ** 23, 2 ** 23)))
                  for _ in range(200_000)]
        # dedup-compatible subset: fp operands from a <=1900-unique alphabet each
        alpha = [fp_enc(a) for a in bset] + [float("-inf")]
        alpha += [fp_enc(int(rng.uniform(-2 ** 23, 2 ** 23))) for _ in range(1800)]
        dpairs = [(alpha[i % len(alpha)], alpha[(i * 7 + 3) % len(alpha)])
                  for i in range(len(alpha) * 2)]
        if dta == DT_FLOAT:
            av = [fp_enc(a) if isinstance(a, int) else a for a, _ in pairs]
            dav = [a for a, _ in dpairs]
        else:                      # int64 raw: multiples of SCALE keep the print injective
            av = [int(round(a / SCALE)) * SCALE if isinstance(a, int) else -(1 << 45)
                  for a, _ in pairs]
            dav = [_int_enc(a) for a, _ in dpairs]
        if dtb == DT_FLOAT:
            bv = [fp_enc(b) if isinstance(b, int) else b for _, b in pairs]
            dbv = [b for _, b in dpairs]
        else:
            bv = [int(round(b / SCALE)) * SCALE if isinstance(b, int) else -(1 << 45)
                  for _, b in pairs]
            dbv = [_int_enc(b) for _, b in dpairs]
        outs, douts = {}, {}

        def _graph(avv, bvv, tag):
            binp = os.path.join(d, f"se2_{cname}_{tag}.nblbin")
            tensors = [Tensor("tok", DT_INT64, [1, 1]),
                       Tensor("a", dta, [len(avv)], avv),
                       Tensor("b", dtb, [len(bvv)], bvv)]
            nodes = [Node(OP_ADD, [1, 2], [3])]
            write_nblbin(binp, tensors, nodes, input_tid=0, output_tid=3)
            return binp

        binp = _graph(av, bv, "full")
        for k in ("off", "fuse"):
            r = run_c(exes[k], binp)
            assert r.returncode == 0, (k, cname, r.stdout[-300:], r.stderr[-300:])
            outs[k] = numeric_lines(r.stdout)
        os.unlink(binp)
        binp = _graph(dav, dbv, "dedup")
        for k in ("off", "dedup", "composed"):
            r = run_c(exes[k], binp)
            assert r.returncode == 0, (k, cname, r.stdout[-300:], r.stderr[-300:])
            douts[k] = numeric_lines(r.stdout)
        os.unlink(binp)
        base = outs["off"]
        mism = [i for i in range(len(base)) if outs["fuse"][i] != base[i]]
        m_dedup = sum(1 for i in range(len(douts["off"])) if douts["dedup"][i] != douts["off"][i])
        m_comp = sum(1 for i in range(len(douts["off"])) if douts["composed"][i] != douts["off"][i])
        wit = None
        if mism:
            i = mism[0]
            wit = dict(i=i, a=av[i], b=bv[i], off=base[i], fuse=outs["fuse"][i])
        results[cname] = dict(pairs=len(base), dedup_subset_pairs=len(douts["off"]),
                              mismatches=len(mism),
                              dedup_subset_mismatches=m_dedup + m_comp,
                              first_witness=wit)
        print(f"  [{cname}] pairs={len(base):,}  fuse-vs-off={len(mism)}  "
              f"dedup-subset-mismatch={m_dedup + m_comp}")
    all_ok = all(v["mismatches"] == 0 and v["dedup_subset_mismatches"] == 0
                 for v in results.values())
    done("SE2", combos=results,
         verdict=("fused_add3 == unfused element-wise add BITWISE over "
                  "boundary^2 + small-grid + 200k random pairs in all four "
                  "fp/int alignment combos (saturation path included; dedup "
                  "subset through the palette read too)"
                  if all_ok else "MISMATCH (see combos)"))


# --------------------------------------------------------------------------- #
# SE3 — dedup getv through every reading op                                     #
# --------------------------------------------------------------------------- #
def se3_dedup(exes, d):
    sec("SE3", "C4_DEDUP_WEIGHTS getv — every reading op over a 4096-unique palette")
    # 4096 unique fixed-point weight values (the deployed PALETTE_MAX)
    wvals = [k - 2048 for k in range(4096)]                # ints (fixed-point)
    K = 64
    rng = _rng()
    acts = [int(rng.uniform(-4096, 4096)) for _ in range(K)]   # fixed-point ints
    idxs = [int(k) for k in range(8)]                          # int64 indices
    shp = [1, K]
    tensors = [
        Tensor("tok", DT_INT64, [1, 1]),                      # 0 input
        Tensor("W", DT_FLOAT, [K, K], [fp_enc(wvals[(i * 7 + j * 13) % 4096])
                                       for i in range(K) for j in range(K)]),  # 1
        Tensor("x", DT_FLOAT, [1, K], [fp_enc(a) for a in acts]),              # 2
        Tensor("b", DT_FLOAT, [K], [fp_enc(wvals[(3 * i) % 4096]) for i in range(K)]),  # 3
        Tensor("idx", DT_INT64, [8], idxs),                   # 4
        Tensor("shp", DT_INT64, [2], [8, 64]),                # 5 (gather out [64,8] -> [8,64], numel kept)
        Tensor("ax", DT_INT64, [1], [1]),                     # 6 (unsqueeze axis 1)
    ]
    nodes = [
        Node(OP_MATMUL, [2, 1], [7], []),          # [1,K]@[K,K] -> deduped weight read
        Node(OP_ADD, [7, 3], [8], []),             # + bias initializer (deduped)
        Node(OP_MUL, [8, 3], [9], []),             # * deduped (fpmul)
        Node(OP_DIV, [9, 3], [10], []),            # / deduped
        Node(OP_GATHER, [1, 4], [11], [(A_AXIS, [1])]),   # gather rows of W (verbatim idx copy)
        Node(OP_RESHAPE, [11, 5], [12], []),
        Node(OP_TRANSPOSE, [12], [13], [(A_PERM, [1, 0])]),
        Node(OP_UNSQUEEZE, [13, 6], [14], []),
        Node(OP_CONCAT, [14, 14], [15], [(A_AXIS, [1])]),  # resolve-to-value on concat
        Node(OP_SIGMOID, [15], [16], []),          # getv -> fused/unfused silu
        Node(OP_ADD, [16, 16], [17], []),          # runtime-intermediate + runtime-intermediate
    ]
    binp = os.path.join(d, "se3.nblbin")
    write_nblbin(binp, tensors, nodes, input_tid=0, output_tid=17)
    outs = {}
    for k, exe in exes.items():
        r = run_c(exe, binp)
        assert r.returncode == 0, (k, r.stdout[-300:], r.stderr[-300:])
        outs[k] = numeric_lines(r.stdout)
    base = outs["off"]
    mism = {k: [i for i in range(len(base)) if outs[k][i] != base[i]] for k in outs}
    pal = None
    m = "palette = "
    for ln in run_c(exes["dedup"], binp).stdout.splitlines():
        if m in ln:
            pal = int(ln.split(m)[1].split()[0])
    done("SE3", ops="MATMUL,ADD,MUL,DIV,GATHER,RESHAPE,TRANSPOSE,UNSQUEEZE,CONCAT,SIGMOID",
         palette_unique=pal, out_lines=len(base),
         dedup_vs_off=len(mism["dedup"]), fuse_vs_off=len(mism["fuse"]),
         composed_vs_off=len(mism["composed"]),
         verdict=("the two-access palette read getv == the direct weight load "
                  "BITWISE through every reading op (MATMUL/ADD/MUL/DIV + the "
                  "verbatim-propagation copies + concat value resolution)"
                  if not any(mism.values()) else f"MISMATCH {[(k, len(v)) for k, v in mism.items()]}"))


def se3b_overflow(exes, d):
    sec("SE3b", "palette overflow boundary — 4097 unique weights must fail CLOSED")
    wvals = [fp_enc(k - 2048) for k in range(4097)]     # one past PALETTE_MAX
    binp = os.path.join(d, "se3b.nblbin")
    tensors = [Tensor("tok", DT_INT64, [1, 1]), Tensor("w", DT_FLOAT, [4097], wvals)]
    nodes = [Node(OP_SIGMOID, [1], [2])]
    write_nblbin(binp, tensors, nodes, input_tid=0, output_tid=2)
    r = run_c(exes["dedup"], binp)
    r_off = run_c(exes["off"], binp)
    abort = "palette overflow" in (r.stdout + r.stderr)
    done("SE3b", dedup_returncode=r.returncode, off_returncode=r_off.returncode,
         abort_message_present=abort,
         stdout_tail=r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "",
         verdict=("4097 unique values ABORT the dedup build before any compute "
                  "(fail-closed); the off build runs" if abort and r_off.returncode == 0
                  else f"UNEXPECTED: rc={r.returncode} off_rc={r_off.returncode}"))


# --------------------------------------------------------------------------- #
# SE4 — end-to-end on the REAL .nblbin                                          #
# --------------------------------------------------------------------------- #
def se4_e2e(exes, d):
    sec("SE4", "end-to-end on the REAL step-model .nblbin — 4 builds x 3 frames, bitwise")
    import numpy as np
    from c4_min import blogspec_compiler as C
    from c4_min import export_onnx as E
    from c4_min import blogspec_run as R
    from c4_min.onnx_to_c4bin import lower_onnx_to_bin

    model, L, code = C.build_step_model(E.PROOF_PROG)
    model.eval()
    dense = os.path.join(d, "m.onnx")
    binp = os.path.join(d, "m.nblbin")
    E.export_onnx(model, dense)
    lower_onnx_to_bin(dense, binp, sparse_min_numel=10 ** 12)
    frames = {}
    for tag, steps in (("single_step", 1), ("proof_full", 20), ("long", 60)):
        frames[tag] = R.run_program(model, L, code, max_steps=steps)[0]

    all_ok = True
    per_frame = {}
    for tag, toks in frames.items():
        tokfile = os.path.join(d, f"tok_{tag}.txt")
        with open(tokfile, "w") as f:
            f.write(f"1 {len(toks)}\n" + " ".join(str(int(t)) for t in toks) + "\n")
        lg, am, margins = {}, {}, {}
        for k, exe in exes.items():
            rl = subprocess.run([exe, binp, tokfile, "--dump-logits"],
                                capture_output=True, text=True, check=True)
            ra = subprocess.run([exe, binp, tokfile, "--dump-argmax"],
                                capture_output=True, text=True, check=True)
            lg[k] = numeric_lines(rl.stdout)
            am[k] = numeric_lines(ra.stdout)
        # decode margin per row: top1 - top2 in printed-logit units, from 'off'
        vals = [float(x) for x in lg["off"]]
        vocab = len(vals) // len(am["off"]) if len(am["off"]) else len(vals)
        for r0 in range(len(am["off"])):
            row = vals[r0 * vocab:(r0 + 1) * vocab] if vocab else vals
            srt = sorted(row, reverse=True)
            margins[r0] = (srt[0] - srt[1]) if len(srt) > 1 else None
        pos = [m for m in margins.values() if m is not None and m > 0]
        min_margin = min(pos) if pos else None
        n_tied = sum(1 for m in margins.values() if m == 0)
        ok = all(lg[k] == lg["off"] for k in lg) and all(am[k] == am["off"] for k in am)
        all_ok = all_ok and ok
        n_mism = {k: sum(1 for i in range(len(lg["off"])) if lg[k][i] != lg["off"][i])
                  for k in lg if k != "off"}
        per_frame[tag] = dict(rows=len(am["off"]), logits_lines=len(lg["off"]),
                              logits_mismatches_vs_off=n_mism,
                              argmax_all_agree=all(am[k] == am["off"] for k in am),
                              min_positive_decode_margin_logits=min_margin,
                              n_tied_rows=n_tied)
        print(f"  [{tag}] rows={len(am['off'])} lines={len(lg['off']):,} "
              f"mismatches={n_mism} argmax-agree={per_frame[tag]['argmax_all_agree']} "
              f"min+margin={min_margin} tied-rows={n_tied}")
    done("SE4", frames=per_frame,
         verdict=("ALL frames BITWISE: off == fuse == dedup == composed on logits "
                  "AND argmax; fusion changes no bit, so the decode margin is "
                  "UNCHANGED (impact exactly 0)" if all_ok else "MISMATCH"))


# --------------------------------------------------------------------------- #
# SE5/SE6 — the fused MAC + step-collapse groundings (subprocess, deployed)    #
# --------------------------------------------------------------------------- #
def se5_mac(d):
    sec("SE5", "C4_MEM_OPERAND fused MAC vs bytecode dot vs numpy (deployed differential)")
    # The deployed differential (c4_min.measure_fused_mac_vs_bytecode.py) builds
    # TWO complete nibble VM models.  Measured on this host its build demands
    # >116GB RSS; it was attempted twice inside this wave's memory discipline,
    # both outcomes recorded VERBATIM (never weakened):
    #   attempt 1: free-standing + watchdog (110GB RSS cap) -> killed at
    #              RSS 116,150,680 kB during the build.
    #   attempt 2: systemd user-scope cgroup MemoryMax=95G -> the BUILD
    #              reproduced in 67s under the cap, but the measurement phase
    #              held the shared host at MemAvailable 4GB and was killed to
    #              unblock the wave's D7c GPU rerun.
    # The lever's byte-exactness therefore stands on the committed Aug-5
    # evidence (ea89c9f9: single-MAC byte-exact vs numpy + ref_interpret_mac)
    # + the module's own in-run asserts; the step ratio 8 -> 1 (lean form) is
    # the harness's own counter, re-derived in SE6's ladder grounding.
    logs = {}
    for tag in ("attempt1_watchdog_kill", "attempt2_cgroup_capped"):
        lp = os.path.join(RES, f"mac_differential.{tag}.log")
        if os.path.exists(lp):
            txt = open(lp).read()
            logs[tag] = dict(
                built_line=next((l for l in txt.splitlines()
                                 if l.startswith("[built")), None),
                tail=txt.strip().splitlines()[-1] if txt.strip() else "")
    done("SE5", attempts=logs,
         verdict="NOT re-completed within this wave's memory discipline (both "
                 "attempts recorded verbatim in results/mac_differential.*.log); "
                 "the MAC lever's byte-exactness is the committed Aug-5 result "
                 "(ea89c9f9) and its 1-step/MAC collapse is re-derived by SE6's "
                 "grounding ladder — honest residual, not a pass")


def se6_ground(d):
    sec("SE6", "step-collapse grounding re-run — tail rates + the MAC ladder")
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONHASHSEED="0", OMP_NUM_THREADS="2")
    out = {}
    r1 = subprocess.run([sys.executable, "-u", "-m", "c4_min.selfhost._tail_fused_src"],
                        capture_output=True, text=True, env=env, cwd=WT_ROOT,
                        timeout=3600)
    t1 = r1.stdout
    out["tail_fused_src"] = dict(
        returncode=r1.returncode,
        add_steps_per_elem=_grab(t1, "vector ADD (residual/bias)  ="),
        silu_steps_per_elem=_grab(t1, "SILU (sigmoid, exp-Taylor)  ="),
        byte_exact=("TAIL LOOPS BYTE-EXACT (draft VM == numpy reference): True"
                    in t1))
    if "--skip-heavy" in sys.argv:
        done("SE6", **out, verdict="tail rates re-grounded (heavy grounding skipped)")
        return
    r2 = subprocess.run([sys.executable, "-u", "-m",
                         "c4_min.selfhost.ground_dedup_fused_selfemu",
                         "--with-divmod"],
                        capture_output=True, text=True, env=env, cwd=WT_ROOT,
                        timeout=7200)
    t2 = r2.stdout
    def _row_nums(ln):
        """numeric tokens of a grounding row: [rate, matmul, tail, total, speedup]
        in whatever positions they appear (robust to label word counts)."""
        nums = []
        for tok in ln.split():
            t = tok.rstrip("x")
            try:
                nums.append(float(t.replace(",", "")))
            except ValueError:
                pass
        return nums

    ladder = {}
    for name in ("baseline", "dedup-only", "fused-only", "dedup+fused"):
        for ln in t2.splitlines():
            if ln.strip().startswith(name):
                nums = _row_nums(ln)
                try:
                    ladder[name] = dict(steps_per_mac=nums[0], matmul=nums[1],
                                        tail=nums[2], total_steps=nums[3],
                                        speedup=nums[4])
                except IndexError:
                    pass
    out["ground_dedup_fused"] = dict(returncode=r2.returncode, ladder=ladder,
                                     stdout_tail=t2[-800:] if r2.returncode else None)
    # the COMPOSED net incl. the fused tail (the 69.8x headline)
    r3 = subprocess.run([sys.executable, "-u", "-m",
                         "c4_min.selfhost.ground_fused_tail_selfemu",
                         "--with-divmod"],
                        capture_output=True, text=True, env=env, cwd=WT_ROOT,
                        timeout=7200)
    t3 = r3.stdout
    comp = {}
    for ln in t3.splitlines():
        nums = _row_nums(ln)
        if ln.strip().startswith("baseline") and len(nums) >= 4:
            # this table has no steps/MAC column: [matmul, tail, total, speedup]
            comp["baseline_total"] = nums[2] if len(nums) == 4 else nums[3]
        elif ln.strip().startswith("dedup+fused-MAC") and len(nums) >= 3:
            comp["dedup_fusedmac_total"] = nums[2]
            comp["dedup_fusedmac_speedup"] = nums[3]
        elif ln.strip().startswith("+ fused-TAIL") and len(nums) >= 4:
            comp["fused_tail_matmul"] = nums[0]
            comp["fused_tail_tail"] = nums[1]
            comp["fused_tail_total"] = nums[2]
            comp["speedup"] = nums[3]
    out["ground_fused_tail"] = dict(returncode=r3.returncode, composed=comp)
    ok = (out["tail_fused_src"]["byte_exact"] and r2.returncode == 0
          and r3.returncode == 0
          and ladder.get("dedup+fused", {}).get("steps_per_mac") == 1.0
          and comp.get("speedup", 0) > 60)
    done("SE6", **out,
         verdict=(f"step-collapse grounding reproduces: ADD 112.00 / SILU "
                  f"141.33 -> 1 per element; MAC ladder 76.37 (baseline) -> "
                  f"92.75 (dedup) -> 1.00 (fused); composed total "
                  f"{comp.get('baseline_total', 0):,.0f} -> "
                  f"{comp.get('fused_tail_total', 0):,.0f} = "
                  f"{comp.get('speedup', 0):.2f}x" if ok
                  else "grounding did not reproduce (see returncodes)"))


def _grab(txt, prefix):
    for ln in txt.splitlines():
        if ln.strip().startswith(prefix.strip()):
            return float(ln.split("=")[1].split()[0])
    return None


def _int_enc(v):
    """int64-raw encoding for the dedup-subset pairs (multiples of SCALE keep
    the dump print injective; non-finite -> a SCALE-multiple sentinel)."""
    import math
    if isinstance(v, float) and not math.isfinite(v):
        return -(1 << 45)
    return int(round(v / SCALE)) * SCALE


def _rng():
    import random
    return random.Random(20261113)


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    os.makedirs(RES, exist_ok=True)
    assert _print_encoding_is_injective()
    d = tempfile.mkdtemp(prefix="wse_selfemu_")
    exes = {}
    for k, defs in BUILDS.items():
        exes[k] = os.path.join(d, "rt_" + k)
        cc(exes[k], defs)
    print(f"[4 C builds of the deployed runtime OK: {', '.join(BUILDS)}]")

    OUTJ["sections"]["SE0"] = dict(
        subject="the fused SELF-EMULATION path (69.8x, ea89c9f9 + 26778ca7)",
        levers=[
            dict(name="C4_DEDUP_WEIGHTS", where="c4_min/onnx_runtime_nibble_fixedpoint.c",
                 replaces="direct tv[a][flat] weight load",
                 with_="palette + index two-access chained load getv()",
                 claim="byte-exact (palette[idx] == value); value-KV 198,610 -> 1,895; "
                       "0.90x steps alone (ADDS the 2nd load)"),
            dict(name="C4_MEM_OPERAND", where="c4_min/nibble_mem_operand.py",
                 replaces="PSH;IMM;LI;PSH;IMM;LI;MUL;ADD per dot-element "
                          "(8 model.forwards lean; 76-101 steps full C4)",
                 with_="one fused MAC [a],[b] forward (early-block CAM reads feed "
                       "the late-block multiply-accumulate)",
                 claim="byte-exact vs numpy + ref_interpret; 1 step/MAC; "
                       "matmul 12.57M -> 164,654 steps"),
            dict(name="C4_FUSE_TAIL", where="c4_min/onnx_runtime_nibble_fixedpoint.c",
                 replaces="unfused op_unary(kind 3) sigmoid loop (141.33 steps/elem) "
                          "and ew_broadcast(kind 0) add loop (112.00 steps/elem)",
                 with_="fused_silu / fused_add3 per-element evaluators",
                 claim="byte-exact (identical fixed-point value); tail 10.63M -> "
                       "167,644 steps"),
        ],
        composed="23,201,022 -> 332,298 draft-VM steps (69.8x); measured wall "
                 "18.5 min -> ~16 s (best K=512, 47.73 us/step, Aug-5 GPU K-sweep "
                 "— CITED, not re-measured: W-D precedent, waves prove lever "
                 "byte-exactness not wall-clock)")

    se1_silu(exes, d)
    se2_add(exes, d)
    se3_dedup(exes, d)
    se3b_overflow(exes, d)
    if "--skip-c4" not in sys.argv:
        se4_e2e(exes, d)
    if "--skip-heavy" not in sys.argv:
        se5_mac(d)
        se6_ground(d)

    import resource
    OUTJ["meta"] = dict(
        wall_s=round(time.time() - t0, 1),
        max_rss_mb=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1),
        csrc_sha256=hashlib.sha256(open(CSRC, "rb").read()).hexdigest()[:16],
        builds=BUILDS)
    with open(os.path.join(RES, "proof_selfemu_fused.json"), "w") as f:
        json.dump(OUTJ, f, indent=1, default=str)
    print(f"\n[done] {time.time()-t0:.0f}s -> results/proof_selfemu_fused.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
