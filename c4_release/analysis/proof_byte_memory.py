"""proof_byte_memory.py — exhaustive / bounded-exhaustive checks for byte-addressed
memory on the min-param machines (docs/PROOF_BYTE_MEMORY.md).

Everything here runs the REAL objects:
  (a) c4_min/bytecell/bytecell.py   ByteMemoryCAMCell, _Lane, ByteRowMemory
  (b) c4_min/doom_minparam/bytecam.py   ByteCells, FlatBytes, ByteCoherentCAM

Sections (each prints one PASS/FAIL/COUNTEREXAMPLE line and lands in the JSON):

  E1  decompose            all 2^32 word values, fp64, real inv256 / neg256
  E2  compose              all 2^32 byte 4-tuples, fp64, real place values
  E3  address offsets      all 2^32 addresses x 4 offsets, fp64, real offset
  E4  width gate           all 4 (wact, SC) pairs, real gate
  E5  nibble match lanes   per lane all 16x16 nibble pairs through _addr_key
  E6  select               every row list of length <= 5 over 9 score classes
                           through MemoryCAMCell.read  (+ one large-S BATTERY)
  E7  fp32                 the same cell at dtype=float32: counterexamples;
                           limb-local lemmas that WOULD hold (not built)
  E8  cell sequences       every store sequence up to a bound through the real
                           _Lane(audit=True) (cell evaluated on the row log at
                           every read) against an independent dict memory
  S1  shim sequences       every store sequence up to a bound through the real
                           ByteCells against an independent dict memory
  S2  shim torch object    same, smaller bound, through ByteCoherentCAM.read
  S3  shim fp32 object     same through HalfLimbByteCoherentCAM (if the fp32
                           package is reachable; else SKIPPED)
  S4  bulk_load_pages      seeded start == flat, bounded

    python analysis/proof_byte_memory.py            # everything (~10 min, 8 threads)
    python analysis/proof_byte_memory.py --quick    # skip the three 2^32 sweeps
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "8")
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
C4R = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(C4R, ".."))
sys.path.insert(0, C4R)
sys.path.insert(0, os.path.join(C4R, "c4_min", "bytecell"))
sys.path.insert(0, os.path.join(C4R, "c4_min", "doom_minparam"))
sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))

import bytecell  # noqa: E402
import bytecam  # noqa: E402

MASK = 0xFFFFFFFF
TWO32 = 1 << 32
RESULTS = {}
FIRST = (0, 1)      # --first i/n: only sequences whose FIRST store has choice index % n == i
WINDOW = None       # --window k: shim part, only window k


def report(key, ok, **kw):
    RESULTS[key] = dict(ok=bool(ok), **kw)
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {key}: " + ", ".join(f"{k}={v}" for k, v in kw.items()), flush=True)
    return ok


# --------------------------------------------------------------------------- #
# E1..E3: the three 2^32 sweeps (fp64, real Parameters, the cell's own ops)
# --------------------------------------------------------------------------- #
def sweep_2_32(cell, chunk_bits=22, shard=(0, 1), max_chunks=None):
    """E1 decompose / E2 compose / E3 offsets, every v in [0, 2^32).

    The vectorised expressions are the element-wise ops of
    ``ByteMemoryCAMCell.decompose`` / ``read_word`` / ``row_addresses``:
        nx = floor(x * inv256);  byte = x + neg256 * nx;  x = nx     (3 rounds)
        word = sum_k place[k] * b_k
        qs = a + offset;  qs = qs - 2^32 * floor(qs / 2^32)
    evaluated in torch float64 on CPU (IEEE binary64, round-to-nearest-even).
    """
    n = 1 << chunk_bits
    bad = dict(decompose=0, compose_sum=0, compose_lr=0, compose_rl=0,
               roundtrip=0, offsets=0, inexact_intermediate=0)
    first = {}
    t0 = time.time()
    place, off = cell.place, cell.offset
    si, sn = shard
    chunks = [c for c in range(TWO32 >> chunk_bits) if c % sn == si]
    if max_chunks is not None:
        chunks = chunks[:max_chunks]
    covered = 0
    for c in chunks:
        covered += n
        vi = torch.arange(c * n, (c + 1) * n, dtype=torch.int64)
        x = vi.to(torch.float64)
        # --- E1 decompose
        bs = []
        xi = vi
        for _ in range(3):
            sc = x * cell.inv256                      # exact: power-of-two scale
            # exactness of the intermediate: sc * 256 must give x back exactly
            bad["inexact_intermediate"] += int((sc * 256.0 != x).sum())
            nx = torch.floor(sc)
            b = x + cell.neg256 * nx
            ref_b = xi & 0xFF
            xi = xi >> 8
            m = (b != ref_b.to(torch.float64)) | (nx != xi.to(torch.float64))
            if m.any():
                bad["decompose"] += int(m.sum())
                first.setdefault("decompose", int(vi[m][0]))
            bs.append(b)
            x = nx
        bs.append(x)
        B = torch.stack(bs, dim=-1)                   # (n,4) the 4 bytes of v
        # --- E2 compose: B ranges over ALL byte 4-tuples as v ranges over 2^32
        vf = vi.to(torch.float64)
        w_sum = (place * B).sum(-1)
        w_lr = ((place[0] * B[:, 0] + place[1] * B[:, 1]) + place[2] * B[:, 2]) + place[3] * B[:, 3]
        w_rl = ((place[3] * B[:, 3] + place[2] * B[:, 2]) + place[1] * B[:, 1]) + place[0] * B[:, 0]
        for name, w in (("compose_sum", w_sum), ("compose_lr", w_lr), ("compose_rl", w_rl)):
            m = w != vf
            if m.any():
                bad[name] += int(m.sum())
                first.setdefault(name, int(vi[m][0]))
        # --- E3 offsets: v as an address
        qs = vf.unsqueeze(-1) + off
        qs = qs - 4294967296.0 * torch.floor(qs / 4294967296.0)
        ref = (vi.unsqueeze(-1) + torch.arange(4, dtype=torch.int64)) & MASK
        m = qs != ref.to(torch.float64)
        if m.any():
            bad["offsets"] += int(m.sum())
            first.setdefault("offsets", int(vi[m.any(-1)][0]))
    dt = time.time() - t0
    full = max_chunks is None and len(chunks) == len(
        [c for c in range(TWO32 >> chunk_bits) if c % sn == si])
    dom = f"shard {si}/{sn}: {len(chunks)} chunks of 2^{chunk_bits}, {covered} values"
    report("E1 decompose fp64", full and bad["decompose"] == 0 and bad["inexact_intermediate"] == 0,
           wrong=bad["decompose"], inexact_intermediates=bad["inexact_intermediate"], domain=dom)
    report("E2 compose fp64 (torch sum, left-to-right, right-to-left)",
           full and bad["compose_sum"] + bad["compose_lr"] + bad["compose_rl"] == 0,
           wrong_sum=bad["compose_sum"], wrong_lr=bad["compose_lr"], wrong_rl=bad["compose_rl"], domain=dom)
    report("E3 address offsets fp64, x 4 offsets", full and bad["offsets"] == 0,
           wrong=bad["offsets"], domain=dom, seconds=round(dt, 1))
    if first:
        RESULTS["E1-E3 first counterexamples"] = first
    # the python-int entry points on boundary values (same code path the audit uses)
    edge = [0, 1, 255, 256, 257, 65535, 65536, 16777215, 16777216, 16777217,
            0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF, 0x12345678, 0xDEADBEEF]
    ok = all(cell.decompose(v) == [(v >> (8 * i)) & 0xFF for i in range(4)] and
             cell.row_addresses(v) == [(v + i) & MASK for i in range(4)] for v in edge)
    report("E1/E3 scalar entry points on 16 boundary values", ok, n=len(edge))


def gate_check(cell):
    ok = True
    rows = {}
    for wact in (0.0, 1.0):
        for sc in (0.0, 1.0):
            got = cell.row_active(wact, sc)
            want = [wact] + [1.0 if (wact == 1.0 and sc == 0.0) else 0.0] * 3
            rows[f"wact={int(wact)},sc={int(sc)}"] = got
            ok &= (got == want)
    report("E4 width gate, all 4 (wact, SC) pairs", ok, table=rows)


def lane_check(cell):
    """Per lane k: the key of an address whose only nonzero nibble is nibble k
    dotted with the same for a query -> [nibbles equal] + 7 (the 7 other lanes
    match on nibble 0).  All 8 x 16 x 16 pairs."""
    bad = 0
    for k in range(8):
        a = torch.tensor([float(x << (4 * k)) for x in range(16)], dtype=cell.dtype)
        K = cell._addr_key(a)
        s = K @ K.T
        want = 7.0 + torch.eye(16, dtype=cell.dtype)
        bad += int((s != want).sum())
    # key structure: exactly one nonzero (value 1) in each 16-block
    a = torch.tensor([0.0, 4294967295.0, 305419896.0], dtype=cell.dtype)
    K = cell._addr_key(a).reshape(3, 8, 16)
    struct = bool(((K == 0) | (K == 1)).all() and (K.sum(-1) == 1).all())
    report("E5 nibble match lanes, 8 lanes x 16 x 16", bad == 0 and struct, wrong=bad,
           one_hot_blocks=struct)


def select_check(cell, max_len=5):
    """Every row-address list of length <= max_len over 9 addresses that realise
    scores 8,7,...,0 against query q, with distinct row values; the real
    ``MemoryCAMCell.read`` must return the value of the LAST row equal to q, or 0.
    Two queries per list (q and an address stored nowhere)."""
    q = 0x13579BDF
    classes = [q]
    x = q
    for k in range(8):                      # differ in nibbles 0..k
        x ^= (0x4 << (4 * k))
        classes.append(x)
    q_absent = 0x00000000                   # shares no stored address
    n = bad = 0
    qv = torch.tensor([float(q), float(q_absent)], dtype=cell.dtype)
    for L in range(1, max_len + 1):
        for combo in itertools.product(range(9), repeat=L):
            ra = torch.tensor([float(classes[c]) for c in combo], dtype=cell.dtype)
            rv = torch.arange(1, L + 1, dtype=cell.dtype)
            got = cell.read(ra, rv, qv).tolist()
            want_q = 0
            for i, c in enumerate(combo):
                if c == 0:
                    want_q = i + 1
            n += 1
            if got != [want_q, 0]:
                bad += 1
    report(f"E6 select = last equal-address row or 0, all lists len<={max_len} over 9 score classes",
           bad == 0, lists=n, wrong=bad)
    # BATTERY: one large table with many duplicates (sampled, not a proof)
    g = torch.Generator().manual_seed(0)
    S = 20000
    ra = torch.randint(0, 64, (S,), generator=g).to(cell.dtype) + 4294967264.0 - 32
    rv = torch.randint(0, 256, (S,), generator=g).to(cell.dtype)
    qs = torch.arange(4294967232 - 8, 4294967232 + 72, dtype=torch.float64).to(cell.dtype)
    got = cell.read(ra, rv, qs).tolist()
    last = {}
    for a, v in zip(ra.tolist(), rv.tolist()):
        last[int(a)] = int(v)
    want = [last.get(int(x), 0) for x in qs.tolist()]
    report("E6b BATTERY select on a 20,000-row table (64 addresses, heavy duplicates)",
           got == want, rows=S, queries=len(want))


def softmax_note(cell):
    """What the cell's (computed, unused) softmax would return: recorded so the
    doc can state it.  Two stores to one address -> the soft read is the mean."""
    ra = torch.tensor([100.0, 100.0], dtype=cell.dtype)
    rv = torch.tensor([1.0, 2.0], dtype=cell.dtype)
    q = torch.tensor([100.0], dtype=cell.dtype)
    K, Q = cell._addr_key(ra), cell._addr_key(q)
    w = torch.softmax(cell.match_temp * (Q @ K.T), dim=-1)
    soft = float((w @ rv).item())
    hard = int(cell.read(ra, rv, q).item())
    # non-match leak for unique addresses: one row differing in 1 nibble
    ra2 = torch.tensor([100.0, 101.0], dtype=cell.dtype)
    w2 = torch.softmax(cell.match_temp * (Q @ cell._addr_key(ra2).T), dim=-1)
    RESULTS["softmax (unused by the read) on a duplicate address"] = dict(
        soft_read=soft, hard_read=hard, weights=w.tolist(),
        one_nibble_off_weight=float(w2[0, 1]), temp=float(cell.match_temp))
    print(f"[NOTE] soft read of (1 then 2 at one address) = {soft}; hard select = {hard}; "
          f"weight of a 1-nibble-off row = {float(w2[0, 1]):.3e}", flush=True)


# --------------------------------------------------------------------------- #
# E7: fp32
# --------------------------------------------------------------------------- #
def fp32_check():
    c32 = bytecell.ByteMemoryCAMCell(dtype=torch.float32)
    cex = {}
    v = 0x01000001
    cex["decompose(0x01000001)"] = dict(got=c32.decompose(v), want=[1, 0, 0, 1])
    cex["row_addresses(0x01000001)"] = dict(
        got=c32.row_addresses(v), want=[(v + i) & MASK for i in range(4)])
    ra = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)
    rv = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    cex["read_word(bytes 01 00 00 01 at 0..3, q=0)"] = dict(
        got=c32.read_word(ra, rv, 0), want=0x01000001)
    # address aliasing: a byte stored at 0x01000000 is returned by a read at
    # 0x01000001 (never written): the query address is not an fp32 number
    ra = torch.tensor([float(0x01000000)], dtype=torch.float32)
    rv = torch.tensor([0x5A], dtype=torch.float32)
    cex["read_bytes4(row at 0x01000000, q=0x01000001)[0]"] = dict(
        got=int(c32.read_bytes4(ra, rv, 0x01000001)[0]), want=0)
    refuted = all(d["got"] != d["want"] for d in cex.values())
    # smallest failing value / address
    xs = torch.arange(0, 1 << 25, dtype=torch.int64)
    xf = xs.to(torch.float32)
    first_unrep = int(xs[(xf.to(torch.int64) != xs)][0])
    report("E7 fp32 cell != flat memory", refuted,
           counterexamples=cex, smallest_non_fp32_integer=first_unrep)

    # limb-local lemmas (a 16-bit-half variant; NOT BUILT): all in float32
    h = torch.arange(0, 1 << 16, dtype=torch.float32)
    hi_i = torch.arange(0, 1 << 16, dtype=torch.int64)
    inv256 = torch.tensor(1.0 / 256.0, dtype=torch.float32)
    neg256 = torch.tensor(-256.0, dtype=torch.float32)
    nx = torch.floor(h * inv256)
    b0 = h + neg256 * nx
    ok_dec = bool((b0 == (hi_i & 0xFF).float()).all() and (nx == (hi_i >> 8).float()).all())
    ok_cmp = bool((b0 + 256.0 * nx == h).all())
    # address low half + k with carry into the high half
    ok_off = True
    for k in range(4):
        s = h + float(k)
        carry = torch.floor(s * torch.tensor(1.0 / 65536.0, dtype=torch.float32))
        lo = s - 65536.0 * carry
        ok_off &= bool((lo == ((hi_i + k) & 0xFFFF).float()).all()
                       and (carry == ((hi_i + k) >> 16).float()).all())
    for carry in (0.0, 1.0):
        s = h + carry
        wrap = torch.floor(s * torch.tensor(1.0 / 65536.0, dtype=torch.float32))
        hi2 = s - 65536.0 * wrap
        ok_off &= bool((hi2 == ((hi_i + int(carry)) & 0xFFFF).float()).all())
    RESULTS["E7b-note"] = dict(ok=ok_dec and ok_cmp and ok_off, what="fp32 limb-local lemmas (16-bit halves; variant NOT BUILT): decompose / compose / "
           "offset+carry exact in float32, all 2^16 halves; constants retyped for a NOT-BUILT variant, so a note, not a proof",
           decompose=ok_dec, compose=ok_cmp, offset_carry=ok_off)
    print("[NOTE] E7b", RESULTS["E7b-note"], flush=True)


# --------------------------------------------------------------------------- #
# sequence enumeration helpers
# --------------------------------------------------------------------------- #
def flat_read(mem, c):
    return sum(mem.get((c + i) & MASK, 0) << (8 * i) for i in range(4))


def op_choices(window, depth, bulk=()):
    """(kind, addr, payload) for the op at position `depth`: word / byte store at
    every window address with a FRESH tagged value (distinct nonzero bytes per op
    and byte position) or zero; optional bulk byte stores of the given lengths."""
    out = []
    t = 0x10 * (depth + 1)
    for a in window:
        out.append(("w", a, (t + 1) | ((t + 2) << 8) | ((t + 3) << 16) | ((t + 4) << 24)))
        out.append(("w", a, 0))
        out.append(("b", a, t + 5))
        out.append(("b", a, 0))
        for n in bulk:
            out.append(("B", a, bytes((t + 6 + i) & 0xFF for i in range(n))))
    return out


def op_bytes(op):
    kind, a, p = op
    if kind == "w":
        return [((a + i) & MASK, (p >> (8 * i)) & 0xFF) for i in range(4)]
    if kind == "b":
        return [(a & MASK, p & 0xFF)]
    return [((a + i) & MASK, x) for i, x in enumerate(p)]


# ---- E8: the real cell on the row log, through _Lane(audit=True) ------------ #
def _cell_worker(args):
    window, L, first_op, reads = args
    torch.set_num_threads(1)
    cell = bytecell.ByteMemoryCAMCell()
    lane = bytecell._Lane(cell, audit=True)
    mem = {}
    stats = dict(nodes=0, reads=0, bad=0, first=None)

    def apply(op):
        undo = [(x, lane.rb(x), mem.get(x)) for x, _ in op_bytes(op)]
        n_rows = lane.n_rows
        kind, a, p = op
        if kind == "w":
            lane.ww(a, p)
        else:
            lane.wb(a, p)
        for x, b in op_bytes(op):
            mem[x] = b
        return undo, n_rows

    def revert(tok):
        undo, n_rows = tok
        for x, old_lane, old_mem in reversed(undo):
            lane._wb(x, old_lane)
            if old_mem is None:
                mem.pop(x, None)
            else:
                mem[x] = old_mem
        lane.n_rows = n_rows

    def check(seq):
        stats["nodes"] += 1
        for c in reads:
            try:
                got = lane.rw(c)               # raises if cell != shortcut
            except AssertionError as e:        # pragma: no cover
                got = ("cell!=shortcut", str(e))
            stats["reads"] += 1
            if got != flat_read(mem, c):
                stats["bad"] += 1
                if stats["first"] is None:
                    stats["first"] = dict(seq=[(k, hex(a), repr(p)) for k, a, p in seq],
                                          read=hex(c), got=str(got), want=hex(flat_read(mem, c)))

    def rec(seq):
        check(seq)
        if len(seq) == L:
            return
        for op in op_choices(window, len(seq)):
            tok = apply(op)
            rec(seq + [op])
            revert(tok)

    tok = apply(first_op)
    rec([first_op])
    revert(tok)
    return stats


def cell_sequences(name, window, L, procs=8):
    reads = sorted({(a + d) & MASK for a in window for d in range(-3, 4)})
    allops = op_choices(window, 0)
    jobs = [(window, L, op, reads) for k, op in enumerate(allops) if k % FIRST[1] == FIRST[0]]
    t0 = time.time()
    with mp.Pool(procs) as pool:
        res = pool.map(_cell_worker, jobs, chunksize=1)
    nodes = sum(r["nodes"] for r in res)
    nreads = sum(r["reads"] for r in res)
    bad = sum(r["bad"] for r in res)
    first = next((r["first"] for r in res if r["first"]), None)
    report(f"E8 cell on the row log == flat bytes, all sequences len<={L}, {name}", bad == 0,
           window=[hex(a) for a in window], choices_per_op=len(allops),
           first_op_shard=f"{FIRST[0]}/{FIRST[1]}", sequences=nodes,
           word_reads_through_cell=nreads, wrong=bad, first=first,
           seconds=round(time.time() - t0, 1))


# ---- S1: the shim's ByteCells ------------------------------------------------ #
def shim_dfs(make, read, window, L, bulk, reads, in_domain=None):
    """Enumerate every sequence of length <= L (prefix tree; state rebuilt by
    replay at each node — the shim has derived state with no cheap undo).
    Returns counts and the first mismatch."""
    stats = dict(nodes=0, reads=0, bad=0, first=None)

    def run(seq):
        obj = make()
        mem = {}
        for op in seq:
            kind, a, p = op
            if kind == "w":
                obj.write_word(a, p)
            elif kind == "b":
                obj.write_byte(a, p)
            else:
                obj.write_bytes(a, p)
            for x, b in op_bytes(op):
                mem[x] = b
        stats["nodes"] += 1
        for c in reads:
            stats["reads"] += 1
            got = read(obj, c)
            if got != flat_read(mem, c):
                stats["bad"] += 1
                if stats["first"] is None or len(seq) < stats["first"]["len"]:
                    stats["first"] = dict(len=len(seq),
                                          seq=[(k, hex(a), repr(p)) for k, a, p in seq],
                                          read=hex(c), got=hex(got), want=hex(flat_read(mem, c)))
        return obj

    def rec(seq):
        obj = run(seq)
        if len(seq) == L:
            return
        for k, op in enumerate(op_choices(window, len(seq), bulk)):
            if in_domain is not None and not in_domain(op):
                continue
            if not seq and k % FIRST[1] != FIRST[0]:
                continue
            rec(seq + [op])
        del obj

    rec([])
    return stats


def _store_in_domain(op):
    """The no-wrap store domain of theorem S: the written bytes do not wrap."""
    kind, a, p = op
    n = 4 if kind == "w" else (1 if kind == "b" else len(p))
    return a + n <= TWO32


def _shim_job(args):
    name, window, L, bulk, reads, restrict = args[:6]
    cls = bytecam.ByteCells
    if len(args) > 6 and args[6] == "wrapfix":
        import bytecam_wrapfix
        cls = bytecam_wrapfix.ByteCellsWrapFix
    return shim_dfs(cls, lambda o, c: o.read(c), window, L, bulk, reads,
                    in_domain=_store_in_domain if restrict else None)


def wrapfix_sequences(L=3, procs=2):
    """the PROPOSED fix (bytecam_wrapfix.ByteCellsWrapFix) on the wrap window,
    every address incl. wrap, no domain restriction."""
    wrapw = [(TWO32 - 4 + i) & MASK for i in range(8)]
    reads = sorted({(a + d) & MASK for a in wrapw for d in range(-4, 9)})
    st = _shim_job(("wrapfix", wrapw, L, (3,), reads, False, "wrapfix"))
    report(f"S5 ByteCellsWrapFix (PROPOSED) == flat bytes, all sequences len<={L}, stores at "
           f"2^32-4..3 incl. wrap, reads at every address within -4..+8", st["bad"] == 0,
           sequences=st["nodes"], reads=st["reads"], wrong=st["bad"], first=st["first"])


def shim_sequences(L_override=None, procs=2, wrap_only=False):
    mid = list(range(0x1000, 0x1008))
    page = list(range(0xFFFB, 0x10003))
    low = list(range(0, 8))
    top = list(range(TWO32 - 8, TWO32))
    wrapw = [(TWO32 - 4 + i) & MASK for i in range(8)]
    rd = lambda w: sorted({(a + d) & MASK for a in w for d in range(-4, 9)})  # noqa: E731
    rd_nowrap = lambda w: [c for c in rd(w) if c <= TWO32 - 4]              # noqa: E731
    jobs = [
        ("mid 0x1000..0x1007", mid, 4, (3,), rd(mid), False),
        ("64K page boundary 0xFFFB..0x10002", page, 4, (3,), rd(page), False),
        ("address 0..7 (reads at c <= 2^32-4)", low, 4, (3,), rd_nowrap(low), False),
        ("top 2^32-8..2^32-1, non-wrapping stores (reads at c <= 2^32-4)", top, 4, (3,),
         rd_nowrap(top), True),
        ("FULL domain incl. wrap: stores at 2^32-4..3, reads everywhere", wrapw, 2, (3,),
         rd(wrapw), False),
    ]
    jobs = [j for j in jobs if ("FULL domain" in j[0]) == wrap_only]
    if WINDOW is not None and not wrap_only:
        jobs = [jobs[WINDOW]]
    if L_override is not None:
        jobs = [(a, b, L_override, d, e, f) for a, b, _c, d, e, f in jobs]
    with mp.Pool(min(procs, len(jobs))) as pool:
        res = pool.map(_shim_job, jobs, chunksize=1)
    for (name, window, L, bulk, reads, restrict), st in zip(jobs, res):
        key = f"S1 ByteCells == flat bytes, all sequences len<={L}, {name}" + (
            f", first-store shard {FIRST[0]}/{FIRST[1]}" if FIRST[1] > 1 else "")
        if "FULL domain" in name:
            RESULTS[key] = dict(ok=st["bad"] == 0, sequences=st["nodes"], reads=st["reads"],
                                wrong=st["bad"], first=st["first"])
            RESULTS["S1 ByteCells == flat bytes, FULL domain incl. wrap"] = dict(
                ok=st["bad"] > 0, wrong=st["bad"], first=st["first"])
            if st["bad"]:
                print(f"[COUNTEREXAMPLE] {key}: wrong={st['bad']} first={st['first']}", flush=True)
            else:
                print(f"[PASS] {key}: sequences={st['nodes']} (wrap fix present)", flush=True)
        else:
            report(key, st["bad"] == 0, sequences=st["nodes"], reads=st["reads"],
                   wrong=st["bad"], first=st["first"])


def shim_torch_objects(L=3, fp32=False):
    """S2/S3: the torch-facing memory objects the machines actually hold; reads
    go through the parents' unchanged ``read``."""
    ByteCoherentCAM, _VM = bytecam.make_machine_classes()

    class W64:
        def __init__(self):
            self.m = ByteCoherentCAM(1, "cpu", torch.float64)
            self.write_word = self.m.core[0].write_word
            self.write_byte = self.m.core[0].write_byte
            self.write_bytes = self.m.core[0].write_bytes

    def rd64(o, c):
        return int(o.m.read(torch.tensor([float(c)], dtype=torch.float64))[0].item())

    for name, window in (() if fp32 else (("mid", list(range(0x1000, 0x1006))),
                                          ("page boundary", list(range(0xFFFD, 0x10003))))):
        reads = sorted({(a + d) & MASK for a in window for d in range(-4, 8)})
        st = shim_dfs(W64, rd64, window, L, (3,), reads)
        report(f"S2 ByteCoherentCAM.read (fp64 object) == flat bytes, all sequences len<={L}, {name}",
               st["bad"] == 0, sequences=st["nodes"], reads=st["reads"], wrong=st["bad"],
               first=st["first"])

    if fp32:
        return _shim_fp32(L)
    # the machine-facing tensor write path: word vs byte chosen by byte_lane
    m = ByteCoherentCAM(1, "cpu", torch.float64)
    T = lambda x: torch.tensor([float(x)], dtype=torch.float64)  # noqa: E731
    m.byte_lane = [False]
    m.write(T(0x2000), T(0x44332211), T(1.0))
    m.byte_lane = [True]
    m.write(T(0x2002), T(0xAABBCCEE), T(1.0))        # SC stores the low byte only
    m.write(T(0x2001), T(0x77), T(0.0))              # inactive: no store
    ok = [int(m.read(T(c))[0].item()) for c in (0x2000, 0x1FFF, 0x2002)] == \
        [0x44EE2211, 0xEE221100, 0x44EE]
    report("S2b ByteCoherentCAM.write lane selection (word / byte / inactive)", ok)


def _shim_fp32(L):
    fp32_pkg = os.environ.get(
        "C4_FP32_PKG", os.path.join(REPO, ".claude", "worktrees", "pkg-fp32", "hf_release",
                                    "c4-vm-minflop-fp32"))
    if not os.path.isdir(os.path.join(fp32_pkg, "c4vm_minflop_fp32")):
        alt = os.path.abspath(os.path.join(REPO, "..", "pkg-fp32", "hf_release", "c4-vm-minflop-fp32"))
        fp32_pkg = alt
    if not os.path.isdir(os.path.join(fp32_pkg, "c4vm_minflop_fp32")):
        RESULTS["S3 HalfLimbByteCoherentCAM"] = dict(ok=None, skipped="fp32 package not reachable")
        print("[SKIP] S3: fp32 package not reachable (set C4_FP32_PKG)", flush=True)
        return
    sys.path.insert(0, fp32_pkg)
    Half, _VM32 = bytecam.make_machine_classes_fp32()

    class W32:
        def __init__(self):
            self.m = Half(1, "cpu")
            self.write_word = self.m.core[0].write_word
            self.write_byte = self.m.core[0].write_byte
            self.write_bytes = self.m.core[0].write_bytes

    def rd32(o, c):
        f = lambda x: torch.tensor([float(x)], dtype=torch.float32)  # noqa: E731
        hi, lo = o.m.read(f(c >> 16), f(c & 0xFFFF))
        return (int(hi[0].item()) << 16) | int(lo[0].item())

    for name, window in (("mid", list(range(0x1000, 0x1006))),
                         ("page boundary", list(range(0xFFFD, 0x10003)))):
        reads = sorted({(a + d) & MASK for a in window for d in range(-4, 8)})
        st = shim_dfs(W32, rd32, window, L, (3,), reads)
        report(f"S3 HalfLimbByteCoherentCAM.read (fp32 object) == flat bytes, all sequences len<={L}, {name}",
               st["bad"] == 0, sequences=st["nodes"], reads=st["reads"], wrong=st["bad"],
               first=st["first"], package=fp32_pkg)


def bulk_load_check(max_r=3):
    """S4: bulk_load_pages (checkpoint seeding).  Every placement of <= 3 nonzero
    bytes in a 12-byte window straddling a page boundary, plus the two wrap
    placements; read at every nearby address through the real fp64 object."""
    ByteCoherentCAM, _VM = bytecam.make_machine_classes()
    T = lambda x: torch.tensor([float(x)], dtype=torch.float64)  # noqa: E731
    n = bad = 0
    first = None
    window = list(range(0x1FFFA, 0x20006))
    for r in range(0, max_r + 1):
        for pos in itertools.combinations(window, r):
            pages = {1: bytearray(65536), 2: bytearray(65536)}
            mem = {}
            for i, a in enumerate(pos):
                pages[a >> 16][a & 0xFFFF] = 0x21 + i
                mem[a] = 0x21 + i
            m = ByteCoherentCAM(1, "cpu", torch.float64)
            m.bulk_load_pages({k: bytes(v) for k, v in pages.items()})
            n += 1
            for c in range(0x1FFF4, 0x2000A):
                if int(m.read(T(c))[0].item()) != flat_read(mem, c):
                    bad += 1
                    first = first or (pos, hex(c))
            # a store after seeding keeps the invariant
            m.byte_lane = [False]
            m.write(T(0x1FFFE), T(0xA4A3A2A1), T(1.0))
            for i in range(4):
                mem[0x1FFFE + i] = 0xA1 + i
            for c in range(0x1FFF4, 0x2000A):
                if int(m.read(T(c))[0].item()) != flat_read(mem, c):
                    bad += 1
                    first = first or (pos, hex(c), "after store")
    report(f"S4 bulk_load_pages seeding == flat bytes (<={max_r} nonzero bytes in a 12-byte window "
           "across a page boundary, then one word store)", bad == 0, placements=n, wrong=bad,
           first=first)
    # wrap: a nonzero byte at address 0 -> cells 2^32-3..2^32-1 are composed too?
    m = ByteCoherentCAM(1, "cpu", torch.float64)
    pg = bytearray(65536)
    pg[0] = 0x7E
    m.bulk_load_pages({0: bytes(pg)})
    got = int(m.read(T(MASK))[0].item())
    RESULTS["S4b bulk_load_pages wrap (byte 0 nonzero, read at 2^32-1)"] = dict(
        ok=got == 0x7E00, got=hex(got), want=hex(0x7E00))
    print(f"[{'PASS' if got == 0x7E00 else 'COUNTEREXAMPLE'}] S4b bulk_load_pages wrap: "
          f"read(2^32-1) = {got:#x}, flat = 0x7e00", flush=True)


PARTS = ("shim-wrapfix", "local", "sweep", "fp32", "cellseq-wrap", "cellseq-page", "shim", "shim-wrap",
         "shim-objects", "shim-fp32", "all")


def _verdict(keys_expected_ok, refuted_key=None, summary=""):
    """Print the single PROOF_RESULT line for a queue job and return the exit code.

    keys_expected_ok: RESULTS keys that must all be ok=True for PROVEN.
    refuted_key: for a REFUTED job, the RESULTS key that holds the counterexample
    (that item is ok=True when the counterexample was confirmed)."""
    if refuted_key is not None:
        r = RESULTS.get(refuted_key, {})
        if r.get("ok"):
            print(f"PROOF_RESULT: REFUTED {summary} counterexample={json.dumps(r, default=str)[:900]}")
            return 1
        print(f"PROOF_RESULT: INCONCLUSIVE expected counterexample not reproduced: {refuted_key}")
        return 2
    missing = [k for k in keys_expected_ok if k not in RESULTS]
    bad = [k for k in keys_expected_ok if k in RESULTS and not RESULTS[k].get("ok")]
    if missing or bad:
        print(f"PROOF_RESULT: INCONCLUSIVE failed={bad} missing={missing}")
        return 2
    print(f"PROOF_RESULT: PROVEN {summary}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=PARTS)
    ap.add_argument("--shard", default="0/1", help="i/n for --part sweep: 2^22-chunks c with c %% n == i")
    ap.add_argument("--smoke", action="store_true", help="tiny bounds (timing only; never PROVEN)")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--first", default="0/1", help="i/n: cellseq/shim, first-store choice index %% n == i")
    ap.add_argument("--window", type=int, default=None, help="shim: window index 0..3")
    args = ap.parse_args()
    global FIRST, WINDOW
    FIRST = tuple(int(x) for x in args.first.split("/"))
    WINDOW = args.window
    torch.set_num_threads(max(1, min(4, args.procs)))
    cell = bytecell.ByteMemoryCAMCell()
    RESULTS["constants"] = dict(
        place=cell.place.tolist(), offset=cell.offset.tolist(),
        inv256=float(cell.inv256), neg256=float(cell.neg256), gate=cell.gate.tolist(),
        match_lanes=cell.match_lanes.tolist(), match_temp=float(cell.match_temp),
        dtype=str(cell.dtype), footprint=sum(cell.count_nonzero().values()))
    print("constants (read from the built ByteMemoryCAMCell):", RESULTS["constants"], flush=True)
    part = args.part
    keys0 = set(RESULTS)
    refuted = None
    summary = part
    if part in ("local", "all"):
        gate_check(cell)
        lane_check(cell)
        select_check(cell, max_len=3 if args.smoke else 5)
        softmax_note(cell)
        summary = ("E4 width gate (4/4 cases), E5 nibble lanes (8x16x16), E6 last-match select "
                   "over every row list of length <= 5 over 9 score classes, fp64 built cell")
    if part in ("sweep", "all"):
        i, n = (int(x) for x in args.shard.split("/"))
        sweep_2_32(cell, shard=(i, n), max_chunks=2 if args.smoke else None)
        summary = (f"E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, "
                   f"every v in [0,2^32) in 2^22-chunks c with c%{n}=={i}")
    if part == "fp32":
        fp32_check()
        refuted = "E7 fp32 cell != flat memory"
        summary = "claim 'the byte cell at float32 refines flat byte memory' is false;"
    if part in ("cellseq-wrap", "all"):
        cell_sequences("wrap window 2^32-2..1", [(TWO32 - 2 + i) & MASK for i in range(4)],
                       2 if args.smoke else 4, procs=args.procs)
        summary = ("E8 real cell (row log, MemoryCAMCell.read, read_word) == flat bytes, every "
                   "sequence of <= 4 word/byte stores (16 choices per op) at addresses 2^32-2..1, "
                   "word reads at every address within 3 of the window")
    if part in ("cellseq-page", "all"):
        cell_sequences("64K page boundary 0xFFFD..0x10002", list(range(0xFFFD, 0x10003)),
                       2 if args.smoke else 3, procs=args.procs)
        summary = ("E8 real cell == flat bytes, every sequence of <= 3 stores (24 choices per op) "
                   "at 0xFFFD..0x10002, word reads at every address within 3 of the window")
    if part in ("shim", "all"):
        shim_sequences(L_override=2 if args.smoke else None, procs=args.procs, wrap_only=False)
        summary = ("S1 real ByteCells == flat bytes, every sequence of <= 4 word/byte/3-byte-bulk "
                   "stores in 4 windows (mid, 64K page boundary, 0..7, top non-wrapping), reads "
                   "at c <= 2^32-4 within -4..+8 of the window")
    if part in ("shim-wrap", "all"):
        shim_sequences(L_override=1 if args.smoke else None, procs=args.procs, wrap_only=True)
        refuted = None if part == "all" else "S1 ByteCells == flat bytes, FULL domain incl. wrap"
        summary = "ByteCells refines flat bytes on the FULL 32-bit domain incl. wrap is false;"
    if part in ("shim-wrapfix", "all"):
        wrapfix_sequences(L=1 if args.smoke else 3)
        summary = ("S5 PROPOSED ByteCellsWrapFix == flat bytes, every sequence of <= 3 word/byte/"
                   "3-byte-bulk stores at 2^32-4..3 (wrap incl.), reads at every address within -4..+8")
    if part in ("shim-objects", "all"):
        shim_torch_objects(L=2 if args.smoke else 3, fp32=False)
        bulk_load_check(max_r=1 if args.smoke else 3)
        summary = ("S2 ByteCoherentCAM.read (fp64 torch object, parent read verbatim) == flat "
                   "bytes, every sequence <= 3 stores in 2 windows; S2b lane selection; S4 "
                   "bulk_load_pages, every placement of <= 3 nonzero bytes in a 12-byte page-"
                   "crossing window + one store")
    if part in ("shim-fp32", "all"):
        shim_torch_objects(L=2 if args.smoke else 3, fp32=True)
        summary = ("S3 HalfLimbByteCoherentCAM.read (fp32 package object) == flat bytes, every "
                   "sequence <= 3 stores in 2 windows")
    out = args.out or os.path.join(HERE, "results", f"proof_byte_memory_{part}"
                                   + (f"_{args.shard.replace('/', 'of')}" if part == "sweep" else "")
                                   + (f"_w{args.window}" if args.window is not None else "")
                                   + (f"_f{args.first.replace('/', 'of')}" if args.first != "0/1" else "")
                                   + ("_smoke" if args.smoke else "") + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    print("wrote", out)
    proof_keys = [k for k in RESULTS if k not in keys0 and isinstance(RESULTS[k], dict)
                  and "ok" in RESULTS[k] and not k.startswith(("E6b", "S4b", "E7b"))
                  and "FULL domain" not in k and k != refuted]
    if part == "shim-fp32" and any(RESULTS[k].get("ok") is None for k in RESULTS
                                   if k.startswith("S3")):
        print("PROOF_RESULT: INCONCLUSIVE fp32 package not reachable")
        return 2
    if args.smoke:
        print("PROOF_RESULT: INCONCLUSIVE smoke run (reduced bounds)")
        return 2
    if part == "all":
        print("PROOF_RESULT: INCONCLUSIVE --part all is a convenience run; verdicts are per part")
        return 2
    if args.first != "0/1" or args.window is not None:
        summary += f" [restricted to first-store shard {args.first}, window {args.window}]"
    return _verdict(proof_keys, refuted_key=refuted, summary=summary)


if __name__ == "__main__":
    sys.exit(main())
