"""Frame kernels for evaluator v11 (docs/FRAMES_DOOM_FAITHFUL.md §3.23).  *[draft -- AI-written, pending review]*

A clean-sheet evaluator for the fp32 frame network: ONE THREAD PER VM STEP, end to end, every lane a register.  A
chunk's rows are grouped by the step rows: thread k owns the step row s_k = c0 + 35 k (chunk-relative) and the 34
byte rows that follow it (locals L = 1..34, frame offsets 0..33; L = 0 is the step row).  Three generated kernels:

  P (pre)   per thread: the step row's front (every front cell, the ROLE check), its sublayers up to the fetch, the
            OPCODE-CLASS check (class id), the BYTEF entry; every byte row's front (every front cell, the ROLE check:
            role lanes exactly the expected class's one-hot, token in the class's set), the key checks of every
            support row (flag exactly 1, key bit-identical to the committed reference key), and the MEM_5..8 rows'
            memory-key entries (overlay slots, flag 0 / 1).
  M (main)  per thread, class-sorted: the step row's sublayers [0, Be) for its opcode class (END-needed AND class
            cells, check_v10's masks), with the memory lookups over committed cache + the chunk's overlay; its
            emission entry in registers; then every byte row's prediction (the emission lookup on its own step row,
            the class's select / unembedding over its proven candidates) and the MEM_8 row's HALT entry.
  T (tail)  per thread, class-sorted: the step row's sublayers [Be, end) (the HALT gather reads the previous
            thread's MEM_8 entry) and its unembedding.

Attention: every constant-query head is "latest support entry <= r".  Under the run-time class checks the support
rows of a head are fixed by the frame layout (check_roles: a head's flag is provably 1 on its support classes and
provably 0 on the others), so the winner of every lookup is a STATIC offset (same frame, the thread's own step row,
or the previous frame); a winner before the chunk is the committed cache's latest entry (its position checked).
Every support row's key is checked bit-identical to the committed reference key, so every entry's score is the
reference score (computed once per chunk by exact_dot, as entry_dot) and the uniform-key certificate (k_lookup_rows_
add7's `mx == 0` case) applies with the true second-latest entry (static offset, or the committed cache).
Content heads (fetch, memory) are k_lookup_lsm's lookup over [chunk overlay, delta, base] (gen10.lsm10).

Arithmetic: gen5 / gen8 / gen10's unit and output sums term for term (same literals, same order including the zero-
weight padding terms, --fmad=false), k_lookup_rows_add7's lookup arithmetic, k_unembed_argmax's scan restricted to
the class's proven candidates.  Which cells are evaluated: on a row of class c in kernel X, the backward closure,
within c's proven needed set (END: END-needed AND opcode-class cells), of the lanes kernel X must deliver; the
class's own role lane is the literal 1 and its other role / proven-zero lanes the literal 0 after the class check
(P evaluates every front cell on every row and checks them).  check_v11.py re-verifies the closures and the
structural tables independently.

Runtime premises (any failure -> the chunk's fail flag -> the whole chunk again in v7's safe mode): the role / class
checks, the opcode-class check, every certificate, every support flag exactly 1 and every key == the reference key,
the committed caches' keys uniform, a committed winner at its expected position, memory flags in {0, 1}, the
emission entry values (round 6's premise: integral in [0, 255] / {0, 1}).
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from .core import Head
from .gen5 import _Map, _lit, _np
from .gen10 import GENERIC, NLS, _device_helpers, _kinds, _pack_names


def _part_names(spec, plan, li, which, cast):
    """unit names of one FFN part's pack, in the pack's order (core.Compiled: a plan splits a sublayer's units into
    the float64 part and the float32 part, each in sublayer order; no plan: gen10._pack_names)"""
    if plan is None:
        assert cast is None
        return _pack_names(spec, li, which)
    us = [u for u in spec.sub[li] if not isinstance(u, Head)]
    us = [u for u in us if (plan[u.name] == "fp32") == (cast is not None)]
    return [u.name for u in us] if which == "all" else [u.name for u in us if not u.step]

REGS = ["PC", "AX", "SP", "BP", "STK"]
# (v14's input-row kernel) a constant-query head's logit below -IN_FAR with a non-zero weight fails the premise; v2 skips
# a head only below -Uflow - margin (Uflow(float32) = 104.25, Uflow(float64) > 740): a logit >= -IN_FAR is never skipped
IN_FAR = {"float": 100, "double": 700}


def layout_roles():
    """the frame layout: local index L (0 = the step row, 1..34 = frame offsets 0..33) -> role lane"""
    out = ["ROLE_END_0"]
    for r in REGS:
        for d in range(5):
            out.append(f"ROLE_{r}_{d}")
    for d in range(9):
        out.append(f"ROLE_MEM_{d}")
    assert len(out) == 35
    return out


def _unit_rw(u):
    reads = {}
    for l, w in list(u.w) + list(u.gw) + [x for kw, _ in u.keys for x in kw]:
        if float(w) != 0.0:
            reads[l] = reads.get(l, 0.0) + float(w)
    writes = {l for l, w in u.out if float(w) != 0.0}
    return reads, writes


class Plan11:
    """the static structure of v11 (from a V11Runner: v8's role classes, v10's opcode classes, the runner's maps)"""

    def __init__(self, R=None, spec_info=None):
        """R: a V11Runner (code generation); spec_info: (spec, v8 role classes, v10 opcode classes, F) -- the same plan
        from the spec alone (proofs/check_v11.py, CPU: no runner maps)"""
        if R is not None:
            spec = R.net.spec
            self.plan = getattr(R.net, "plan", None)
            v8cls, cls10, F = R._v8cls, R._cls10, int(R._opc[3])
            self.Ag = np.nonzero(R._isA)[0]
            self.Bg = np.nonzero(~R._isA)[0]
        else:
            spec, v8cls, cls10, F = spec_info[:4]
            self.plan = spec_info[4] if len(spec_info) > 4 else None
        self.R, self.spec = R, spec
        # the residual's type: float (fp32 builds) or double (fp64 builds; a mixed-precision plan keeps the residual and
        # every attention sublayer in double and evaluates its fp32 FFN cells in float -- generate()'s ffn)
        self.dt = np.float64 if spec.dtype == np.float64 else np.float32
        self.T = "double" if self.dt == np.float64 else "float"
        self.name = {i: n for n, i in spec.lanes.items()}
        self.nsub = len(spec.sub)
        self.F = int(F)
        self.step_ready = int(spec.ready.get(spec.step_lane, 10 ** 9))
        if R is not None:
            assert self.step_ready == int(R._step_ready)
        self.classes10 = [dict(c) for c in cls10]
        bycls = {c["role_lane"]: c for c in v8cls}
        self.lay = layout_roles()
        self.lcls = [bycls[r] for r in self.lay]                 # class record per local index
        self.end = bycls[spec.step_lane]
        self.e_needed = set(self.end["needed"])
        self.e_live = set(self.end["live"])
        self.e_zero = set(self.end["zero_lanes"])
        self.role_lanes = sorted(l for l in spec.lanes if l.startswith("ROLE_"))
        heads = {}
        if R is not None:
            for li, L in enumerate(R.L):
                if L is not None and L["kind"] == "attn":
                    for hd in L["heads"]:
                        heads[hd["h"].name] = (li, hd)
        else:                       # spec mode: the heads' spec objects only (no maps, no caches)
            for li, L in enumerate(spec.sub):
                for x in L:
                    if isinstance(x, Head):
                        heads[x.name] = (li, dict(h=x, own=True))
        self.heads = heads
        mem = sorted(li for n, (li, hd) in heads.items() if hd["h"].role == "memory")
        emit = sorted(li for n, (li, hd) in heads.items() if hd["h"].role == "emit")
        self.Bm, self.Be = mem[0], emit[-1]
        # spec cells per sublayer: (name, kind, reads, writes, step)
        self.cells = []
        for li, L in enumerate(spec.sub):
            row = []
            for x in L:
                if isinstance(x, Head):
                    reads = {}
                    for rd, _ in x.q:
                        for l, w in rd:
                            if float(w) != 0.0:
                                reads[l] = 1.0
                    writes = {l for od in x.o for l, w in od if float(w) != 0.0}
                    row.append(dict(name=x.name, head=True, reads=reads, writes=writes, step=x.step, li=li, obj=x))
                else:
                    r, w = _unit_rw(x)
                    row.append(dict(name=x.name, head=False, reads=r, writes=w, step=x.step, li=li, obj=x))
            self.cells.append(row)
        self.cell_li = {c["name"]: c["li"] for row in self.cells for c in row}
        # the structural heads: constant-query flag heads with role-determined support (their flag lane is the support
        # class's role lane: check_roles' flag1)
        self.support = [set(c["support"]) for c in self.lcls]
        self.sheads = []                                         # names, fixed order (descriptor slots)
        for n, (li, hd) in sorted(heads.items(), key=lambda kv: (kv[1][0], kv[0])):
            qconst = all(float(w) == 0.0 for rd, _ in hd["h"].q for _, w in rd)
            if R is not None:
                assert qconst == ("odesc5" in hd) or hd["h"].support != "flag", (n, qconst)
            if not qconst or hd["h"].support != "flag":
                continue
            used = any(n in s for s in self.support) or any(n in set(c["needed"]) for c in self.lcls)
            if used:
                self.sheads.append(n)
        self.hslot = {n: i for i, n in enumerate(self.sheads)}
        for n in self.sheads:
            for L, c in enumerate(self.lcls):
                if n in self.support[L]:
                    assert self._flag1(c, n), f"{n}: support flag not provably 1 on {c['role_lane']}"
        # content heads
        self.fetch = [n for n, (li, hd) in heads.items() if hd["h"].role == "fetch"]
        assert len(self.fetch) == 1
        self.fetch = self.fetch[0]
        self.memheads = sorted((n for n, (li, hd) in heads.items() if hd["h"].role == "memory"),
                               key=lambda n: (heads[n][0], n))
        if R is not None:
            from .lsm import LSMCache
            self.memcache = heads[self.memheads[0]][1]["cache"]
            assert all(heads[n][1]["cache"] is self.memcache for n in self.memheads)
            assert isinstance(self.memcache, LSMCache) and isinstance(heads[self.fetch][1]["cache"], LSMCache)
            own = [n for n in self.memheads if heads[n][1]["own"]]
            assert len(own) == 1
            self.memown = own[0]
            self.ls_blocks = {id(heads[self.fetch][1]["cache"]): 0, id(self.memcache): 1}
        else:                       # the shared memory cache's owner: the first memory head in spec order (gpu_frames2)
            self.memown = next(x.name for L in spec.sub for x in L if isinstance(x, Head) and x.role == "memory")
        self._closures()
        if R is not None:           # the spec-level reads equal the runner's maps' (the generated code reads those)
            for n in self.sheads + [self.memown]:
                for which in ("K4", "V4"):
                    assert self.kv_reads(n, which) == self._kv_reads_maps(n, which), (n, which)

    # ------------------------------------------------------------------ helpers
    def gA(self, a):
        return int(self.Ag[int(a)])

    def g_home(self, home, idx):
        return int(self.Bg[int(idx)]) if int(home) else int(self.Ag[int(idx)])

    def _emb_const(self, c, lane, li):
        """the value of embedding lane `lane` on every token of class c, if it is one constant and no cell of the
        class writes the lane before sublayer li; else None"""
        al = set(c["needed"])
        for l2 in range(li):
            for x in self.cells[l2]:
                if lane in x["writes"] and x["name"] in al:
                    return None
        vals = set()
        for t in c["tokens"]:
            v = sum(float(w) for l, w in self.spec.embed.get(int(t), []) if l == lane)
            vals.add(v)
        return vals.pop() if len(vals) == 1 else None

    def flag_value(self, c, n):
        """the value of head n's support flag on every row of class c, if the spec proves it constant (its flag row
        reads the class's role lane = 1, other role / proven-zero lanes = 0, or embedding lanes constant over the
        class's tokens and written by no needed cell before the head), else None"""
        li, hd = self.heads[n]
        h = hd["h"]
        rd, b = h.k[h.flag_dim]
        val = float(b)
        zero = set(c["zero_lanes"])
        for nme, w in rd:
            if float(w) == 0.0:
                continue
            if nme == c["role_lane"]:
                val += float(w)
            elif nme in zero or nme.startswith("ROLE_"):
                pass
            else:
                k = self._emb_const(c, nme, li)
                if k is None:
                    return None
                val += float(w) * k
        return val

    def _flag1(self, c, n):
        return self.flag_value(c, n) == 1.0

    def _flag1_maps(self, c, n):
        li, hd = self.heads[n]
        m = _Map(hd["K4"])
        fd = hd["h"].flag_dim
        val = float(m.b[fd]) if m.b is not None else 0.0
        zero = set(c["zero_lanes"])
        for l, w in zip(m.lane[fd], m.w[fd]):
            if float(w) == 0.0:
                continue
            nme = self.name[self.gA(int(l))]
            if nme == c["role_lane"]:
                val += float(w)
            elif nme in zero:
                pass
            else:
                k = self._emb_const(c, nme, li)
                if k is None:
                    return False
                val += float(w) * k
        return val == 1.0

    def winners(self, n, L):
        """the latest and second-latest support rows of head n at or before local L (relative local indices; the
        frame layout repeats every 35 rows)"""
        out = []
        for d in range(0, 3 * 35):
            Lp = L - d
            if n in self.support[Lp % 35]:
                out.append(Lp)
                if len(out) == 2:
                    return out
        raise AssertionError(f"{n}: no support row within three frames of local {L}")

    def kv_reads(self, n, which):
        """lanes (names) the K / V map of head n reads with a non-zero weight (spec level)"""
        h = self.heads[n][1]["h"]
        rows = [rd for rd, _ in h.k] if which == "K4" else list(h.v)
        return {l for rd in rows for l, w in rd if float(w) != 0.0}

    def _kv_reads_maps(self, n, which):
        """the same from the runner's K4 / V4 maps"""
        hd = self.heads[n][1]
        m = _Map(hd[which])
        out = set()
        for r in range(m.lane.shape[0]):
            for l, w in zip(m.lane[r], m.w[r]):
                if float(w) != 0.0:
                    out.add(self.name[self.gA(int(l))])
        return out

    # ------------------------------------------------------------------ closures
    def allowed(self, c, opc=None):
        """the cells a row of class c may evaluate (names): c's needed set; END rows: END-needed AND (not a step cell
        after the fetch, or computed by opcode class opc) -- check_v10's intersection"""
        nd = set(c["needed"])
        if c is not self.end or opc is None or opc.get("computed") is None:
            return nd
        comp = set(opc["computed"])
        out = set()
        for n in nd:
            li = self.cell_li.get(n)
            cell = next((x for x in self.cells[li] if x["name"] == n), None) if li is not None else None
            if cell is not None and not cell["head"] and cell["step"] and li > self.F and n not in comp:
                continue
            out.add(n)
        return out

    def consts(self, c):
        """lane -> literal after the class check: the class's role lane 1, every other role lane and every proven-
        zero lane 0"""
        out = {}
        for l in self.role_lanes:
            out[l] = 1.0 if l == c["role_lane"] else 0.0
        for l in c["zero_lanes"]:
            out.setdefault(l, 0.0)
        return out

    def closure(self, allowed, sinks, consts, lo, hi, force=()):
        """backward closure over sublayers [lo, hi): (included cell names, needed lanes).  `force`: cells always
        included (the front).  A head of a structural kind reads nothing on the row itself (its value comes from
        the winner row); a content head reads its Q-map lanes."""
        need = set(l for l in sinks if l not in consts)
        inc = set()
        for li in range(hi - 1, lo - 1, -1):
            for cell in self.cells[li]:
                n = cell["name"]
                if n not in allowed and n not in force:
                    continue
                if n not in force and not (cell["writes"] & need):
                    continue
                inc.add(n)
                if cell["head"] and n in self.hslot:
                    continue
                for l in cell["reads"]:
                    if l not in consts:
                        need.add(l)
        return inc, need

    def _closures(self):
        spec = self.spec
        F, Be, nsub, sr = self.F, self.Be, self.nsub, self.step_ready
        self.unemb_reads = {}
        for c in self.lcls:
            rd = set()
            for t in c["unembed_candidates"]:
                for l, w in spec.unembed[int(t)][0]:
                    if float(w) != 0.0:
                        rd.add(l)
            self.unemb_reads[c["role_lane"]] = rd
        front = {x["name"] for li in range(sr + 1) for x in self.cells[li] if not x["step"]}
        self.front = front
        self.front_mode = os.environ.get("NS11_FRONT", "reduced")
        assert self.front_mode in ("full", "reduced")
        mk = [n for n, (li, hd) in self.heads.items() if hd["h"].role == "marker"]
        assert len(mk) == 1
        self.marker = mk[0]
        # ---- P: byte rows.  sinks: every role lane (the check: forced front), the K maps of the class's support heads,
        # the V maps of the class's support heads whose V a P-row or the commit needs (marker, gathers: V read at a
        # sublayer <= 4, i.e. before any boundary), the memory entries (MEM_5..8)
        self.P_rows = {}
        for L in range(1, 35):
            c = self.lcls[L]
            sinks = set()
            for n in self.support[L]:
                if n in self.hslot:
                    sinks |= self.kv_reads(n, "K4")
                    if self.heads[n][0] <= 8:
                        sinks |= self.kv_reads(n, "V4")
                elif n == self.memown:
                    sinks |= self.kv_reads(n, "K4") | self.kv_reads(n, "V4")
            hi = max([self.heads[n][0] for n in self.support[L] if n in self.hslot and self.heads[n][0] <= 8]
                     + [self.heads[self.memown][0] if self.memown in self.support[L] else 0] + [sr + 1])
            if self.front_mode == "full":
                inc, need = self.closure(set(c["needed"]), sinks, {}, 0, hi, force=front)
                need |= set(self.role_lanes)
            else:           # reduced check (proofs/check_front11.py): the marker lookup, P - PM; role lanes literals
                sinks |= {"P", "PM", "LT_" + c["role_lane"].split("_")[1]}
                inc, need = self.closure(set(c["needed"]), sinks, self.consts(c), 0, hi, force={self.marker})
            self.P_rows[L] = dict(inc=inc, need=need, hi=hi)
        # ---- P: step row: front + every END-needed cell up to the fetch (the opcode check reads the OPC lanes), the
        # K maps of its support heads, the BYTEF V
        bytef = [n for n in self.end["support"] if self.heads[n][0] == 8]
        assert len(bytef) == 1
        self.bytef = bytef[0]
        emis = [n for n in self.end["support"] if self.heads[n][0] == Be]
        assert len(emis) == 1
        self.emis = emis[0]
        sinks = {l for l in spec.lanes if l.startswith("OPC_")}
        for n in self.end["support"]:
            sinks |= self.kv_reads(n, "K4")
        sinks |= self.kv_reads(self.bytef, "V4")
        if self.front_mode == "full":
            inc, need = self.closure(self.allowed(self.end), sinks, {}, 0, F + 1, force=front)
            need = need | set(self.role_lanes)
        else:
            sinks = sinks | {"P", "PM", "LT_END"}
            inc, need = self.closure(self.allowed(self.end), sinks, self.consts(self.end), 0, F + 1, force={self.marker})
        # the BYTEF V and every support K are final after F: no END-needed writer in (F, their sublayer)
        late = {l for li in range(F + 1, nsub) for x in self.cells[li] if x["name"] in self.e_needed for l in x["writes"]}
        for n in self.end["support"]:
            assert not (self.kv_reads(n, "K4") & late), f"{n}: K reads a lane written after the fetch on step rows"
        assert not (self.kv_reads(self.bytef, "V4") & {l for li in range(F + 1, 8) for x in self.cells[li]
                                                         if x["name"] in self.e_needed for l in x["writes"]})
        self.P_step = dict(inc=inc, need=need | (sinks - set(self.consts(self.end))), hi=F + 1)
        # ---- M / T: step rows per opcode class (GENERIC: END-needed)
        econ = self.consts(self.end)
        cand = set(self.end["unembed_candidates"])
        self.MT_step = {}
        allc = list(self.classes10) + [dict(id=GENERIC, name="GENERIC", computed=None, live=None, ops=[])]
        self.allc = allc
        for oc in allc:
            al = self.allowed(self.end, oc)
            incT, needT = self.closure(al, self.unemb_reads[spec.step_lane], econ, Be, nsub)
            # lanes T reads that M (or the embedding) delivers: carried if an M cell writes them
            incM0, _ = self.closure(al, needT, econ, 0, Be)
            sinksM = needT | self.kv_reads(self.emis, "V4")
            incM, needM = self.closure(al, sinksM, econ, 0, Be)
            mw = {l for li in range(Be) for x in self.cells[li] if x["name"] in incM for l in x["writes"]}
            carry = sorted(needT & mw)
            self.MT_step[oc["id"]] = dict(incM=incM, needM=needM, incT=incT, needT=needT, carry=carry)
        # ---- M: byte rows (prediction; MEM_8: also the HALT gather's entry)
        self.halt = [n for n in self.sheads if self.heads[n][0] > Be]
        assert len(self.halt) == 1
        self.halt = self.halt[0]
        self.M_rows = {}
        for L in range(1, 35):
            c = self.lcls[L]
            sinks = set(self.unemb_reads[c["role_lane"]])
            if self.halt in self.support[L]:
                sinks |= self.kv_reads(self.halt, "V4")
            inc, need = self.closure(set(c["needed"]), sinks, self.consts(c), 0, nsub)
            self.M_rows[L] = dict(inc=inc, need=need)
        # structural heads each class reads, per kernel (P: front + sublayers < hi; M: the closure)
        self.ncarry = max(len(v["carry"]) for v in self.MT_step.values())


# ====================================================================== code generation
class _Row:
    """the code of one row in one kernel: registers x<g> (global lane ids) inside a C block"""

    def __init__(self, P, inc, need, consts, ind, pack_all=False):
        self.P, self.inc, self.need, self.consts, self.ind = P, inc, need, consts, ind
        self.decl = set()
        self.lines = []
        self.pack_all = pack_all          # step row: the "all" pack after the step lane is final

    def L(self, s):
        self.lines.append(self.ind + s)


def generate(P: Plan11, record=False, ctl=None, mem12=False, msplit=0, in14=False, opt=()):
    """ctl: (negative controls) dict(dropcell=(L or 'step:CLASS', cell name), drophead=(...), dropov=1, stale=1)
    mem12: (evaluator v12, gen12.py) the memory heads read the device-resident store (gen12.ht12) instead of lsm10
    msplit: (v12) > 0: M's 34 byte rows move to a third kernel k11_bytes, `msplit` row groups per step (grid y); the
            step row's emission entry goes through CY rows [ncarry, ncarry + em_dv) (bit-identical copies)
    in14: (v14, gen14.py) the returned source is ONLY the input-row kernel k14_in (its own module; the P / M / T source
            text is unchanged)
    opt: (v14, gen14.py; empty: the source text is unchanged) kernel options, each the SAME values by another route:
            "tok"    a row's token in record mode from its record with the STATIC field index (row s + off of a records
                     chunk, c0 == 0: record k + floor((off - 1) / 35), field (off - 1) mod 35 -- tokv11's own division
                     done at generation time; proofs/check_in14.py T1);
            "fcarry" M's fetch lookup is P's: P stores the winner's value row and weight per step, M forms the same
                     products w * v[j] (the query is the same lanes at the same sublayer: check_v11 S5 for P and M);
            "pm"     a row's position modulo POS_MOD from the thread's step row: pm0 = (p0 + s) mod POS_MOD once, row
                     s + off -> pm0 + off wrapped once (|off| < POS_MOD, p0 + s + off >= 0): the same integer as
                     (p0 + s + off) % POS_MOD (check_in14 T2);
            "ftab"   (needs fcarry) P's fetch lookup finds the base part's group by a hash-table probe (FTH / FTG, built
                     from the part's sorted unique group hashes and verified on the host) instead of the binary search
                     gfind10: the same index (the unique i with gh[i] == h, else -1; check_in14 T3)"""
    opt = frozenset(opt)
    assert opt <= {"tok", "fcarry", "pm", "ftab"}, opt
    assert "ftab" not in opt or "fcarry" in opt
    ctl = ctl or {}
    R, spec, T, dt = P.R, P.spec, P.T, P.dt
    lit = lambda v: _lit(v, dt)
    RINT, FABS = ("rint", "fabs") if T == "double" else ("rintf", "fabsf")
    V = int(R.ETe.shape[1])
    el = [P.gA(x) for x in _np(R.elanes)]
    ekey = {g: k for k, g in enumerate(el)}
    xpos = P.gA(R._xpos) if R._xpos is not None else None
    pmod = int(R.pos_mod or 0)
    U = float(R.Udev)
    out = ["// generated by gen11.py -- do not edit", "#include <torch/extension.h>", "#include <cuda_runtime.h>",
           "#include <ATen/cuda/CUDAContext.h>", "#include <c10/cuda/CUDAGuard.h>", ""]
    nw = (V + 31) // 32
    # token sets per local index
    bm = np.zeros((35, nw), np.uint32)
    for L, c in enumerate(P.lcls):
        for t in c["tokens"]:
            if t < V:
                bm[L, t // 32] |= np.uint32(1 << (t % 32))
    out.append(f"__constant__ uint32_t c_tok11[35][{nw}] = {{" + ", ".join(
        "{" + ", ".join(str(int(x)) for x in row) + "}" for row in bm) + "};")
    oid = _np(R.out_ids).astype(np.int64)
    out.append(f"__constant__ short c_oid11[{len(oid)}] = {{{', '.join(str(int(x)) for x in oid)}}};")
    lane_u, w_u, b_u = (_np(x) for x in R._U5)
    from .gen7 import _quadratic_group
    qg = _quadratic_group(lane_u, w_u, b_u, lane_u.shape[1], dt)
    if qg is not None:
        out.append(f"__constant__ int c_posq11[{qg[2] - qg[1] + 1}] = {{{', '.join(str(int(j)) for j in qg[4])}}};")
    opcl = sorted((l for l in spec.lanes if l.startswith("OPC_")), key=lambda l: int(l.split("_")[1]))
    fam = {}
    for c in P.classes10:
        for o in c["ops"]:
            fam[o] = c["id"]
    camsets = set()
    NH = len(P.sheads)
    # ------------------------------------------------------------------ device helpers
    from . import codec as CC
    ids = [CC.L_REG[r] for r in CC.REGS] + [CC.L_MST, CC.L_MNP, CC.L_END, CC.L_THEND, CC.L_THSTART, CC.L_TOOL, CC.L_HALT]
    tokh = [
        "// the token at chunk row X: token mode (CTX: the 35 tokens before the chunk, TD: the chunk's tokens + the next",
        "// one), or RECORD mode (RMODE 1 / 2 = halted): the fast draft's 32-byte records (cuda/fdx.cu k_expand's function;",
        "// row 0 is token 34 of the previous chunk's last record PRC, row 35 i + 1 + j token j of record i)",
        "__device__ __forceinline__ int tokrec11(const uint32_t* __restrict__ r, int j) {",
        "    uint32_t fl = r[7];",
        f"    if (j < 25) {{ int f = j / 5, b = j % 5; const int rg[5] = {{{', '.join(str(x) for x in ids[:5])}}}; "
        "return b == 0 ? rg[f] : (int)((r[f] >> (8 * (b - 1))) & 255u); }",
        f"    if (j == 34) return (fl & 4u) ? {ids[10]} : {ids[7]};",
        f"    if ((fl & 2u) && j <= 27) return j == 25 ? {ids[8]} : (j == 26 ? (int)((fl >> 8) & 255u) : {ids[9]});",
        f"    if (fl & 1u) return j == 25 ? {ids[5]} : (int)((r[j < 30 ? 5 : 6] >> (8 * ((j - 26) & 3))) & 255u);",
        f"    return j == 25 ? {ids[6]} : 0;",
        "}",
        "__device__ __forceinline__ int tokv11(const int16_t* __restrict__ CTX, const int16_t* __restrict__ TD, "
        "const uint32_t* __restrict__ RC, const uint32_t* __restrict__ PRC, int64_t NREC, int RMODE, int64_t X) {",
        "    if (!RMODE) return X < 0 ? (int)CTX[35 + X] : (int)TD[X];",
        "    const int64_t q = X - 1;",
        "    const int64_t g = q >= 0 ? q / 35 : -((-q + 34) / 35);",
        "    const int j = (int)(q - g * 35);",
        "    if (g < -1) return -1;",
        "    if (g == -1) return tokrec11(PRC, j);",
        "    if (g < NREC) return tokrec11(RC + 8 * g, j);",
        f"    return (RMODE == 2 && g == NREC && j == 0) ? {ids[11]} : -1;",
        "}",
        "#define TOKV(X) tokv11(CTX, TD, RC, PRC, NREC, RMODE, (X))", ""]
    if "tok" in opt:
        tokh = tokh[:-1] + [
            "// (opt tok) tokv11's record branch for record g, field j (both known where it is called: j a literal)",
            "__device__ __forceinline__ int tokr11(const uint32_t* __restrict__ RC, const uint32_t* __restrict__ PRC, "
            "int64_t NREC, int RMODE, int64_t g, int j) {",
            "    if (g < -1) return -1;",
            "    if (g == -1) return tokrec11(PRC, j);",
            "    if (g < NREC) return tokrec11(RC + 8 * g, j);",
            f"    return (RMODE == 2 && g == NREC && j == 0) ? {ids[11]} : -1;",
            "}",
            "#define TOKS(OFF, G_, J_) (RMODE ? tokr11(RC, PRC, NREC, RMODE, k + (G_), (J_)) : "
            "tokv11(CTX, TD, RC, PRC, NREC, 0, s + (OFF)))", ""]

    def tokx(off):
        """the token of chunk row s + off (off a generation-time integer)"""
        if "tok" not in opt:
            return f"TOKV(s + ({off}))"
        if ctl.get("tok_bad") == off:        # (negative control) a wrong static field at every site of this offset
            return f"TOKS({off}, {(off - 1) // 35}, {(off - 1 + 1) % 35})"
        return f"TOKS({off}, {(off - 1) // 35}, {(off - 1) % 35})"
    helpers = tokh + _device_helpers(T) + [
        "// a constant-query lookup whose winner is known (structural): k_lookup_rows_add7's arithmetic from the",
        "// winner's score s (the reference score: every key == the reference key) -- uniform keys (mx == 0)",
        f"__device__ __forceinline__ bool cq11({T} s, bool c, int64_t ri, int64_t pw, bool has2, int64_t p2, {T} rho, "
        f"int64_t cap, {T} U, {T}* wo) {{",
        "    int64_t d0 = ri - pw;",
        "    if (cap > 0 && d0 > cap) d0 = cap;",
        f"    {T} l0 = s - rho * ({T})d0;",
        f"    {T} m = l0 > ({T})0 ? l0 : ({T})0;",
        "    if (c && has2) {",
        "        int64_t d1 = ri - p2;",
        "        if (cap > 0 && d1 > cap) d1 = cap;",
        f"        {T} l1 = s - rho * ({T})d1;",
        f"        {T} tt = l1 - m;",
        "        c = tt <= -U;",
        "    }",
        "    if (!c) return false;",
        f"    {T} ee = exp(l0 - m);",
        f"    {T} den = exp(-m) + ee;",
        "    *wo = ee / den;",
        "    return true;", "}", ""]

    # ------------------------------------------------------------------ emitters
    def init_expr(G, g):
        v = f"ETe[(int64_t){ekey[g]} * {V} + t]" if g in ekey else f"(({T})0)"
        return f"{v} + ({T})pm" if (xpos is not None and g == xpos) else v

    def declare(G, g):
        if g in G.decl:
            return
        G.decl.add(g)
        G.L(f"{T} x{g} = {init_expr(G, g)};")

    def rd(G, g, w, what):
        n = P.name[g]
        if n in G.consts:
            return f"(({T}){G.consts[n]!r})" if G.consts[n] in (0.0, 1.0) else lit(G.consts[n])
        if float(w) != 0.0:
            assert n in G.need or g in G.decl, f"{what}: reads lane {n} (weight {w}) the row does not hold"
            declare(G, g)
            return f"x{g}"
        if g in G.decl:
            return f"x{g}"
        return f"(({T})0)"

    def held(G, g):
        n = P.name[g]
        return n in G.need and n not in G.consts

    def sumx(G, m, j, lg, what, lp=None, cin=None):
        """lp / cin (a float32 part of a mixed plan): the part's literals and the cast of every read register"""
        lp = lit if lp is None else lp
        cin = (lambda x: x) if cin is None else cin
        e = f"({lp(m.w[j, 0])} * {cin(rd(G, lg(int(m.lane[j, 0])), m.w[j, 0], what))})"
        for p in range(1, m.P):
            e = f"({e} + ({lp(m.w[j, p])} * {cin(rd(G, lg(int(m.lane[j, p])), m.w[j, p], what))}))"
        if m.b is not None:
            e = f"({e} + {lp(m.b[j])})"
        return e

    def ffn(G, li, step_row, tag):
        """one FFN sublayer on the row: every part's units from the sublayer's INPUT registers (v2 computes every part
        and both row packs before any output is added), then the parts' outputs added in v2's order (part by part).
        A part of a mixed-precision plan with cast float32 (gpu_frames2._ffn: the input lanes cast to float32, the
        units and the output sums in float32 with the fp32 round constant, the float32 output cast back and added to
        the double residual) is generated with its own type Tp; with no cast Tp == T and the text is unchanged."""
        L = R.L[li]
        parts = []
        for t, (d, C, cast) in enumerate(L["parts"]):
            which = "all" if (step_row and li > P.step_ready and d["all"] is not None) else "ns"
            g = d[which]
            if g is None:
                continue
            names = _part_names(spec, P.plan, li, which, cast)
            assert len(names) == int(g["H"]), (li, t, which, len(names), int(g["H"]))
            if cast is None:
                Tp, lp, cin = T, lit, (lambda x: x)
            else:
                assert T == "double" and P.plan is not None and not g["sinks4"], (li, t)
                Tp, lp, cin = "float", (lambda v: _lit(v, np.float32)), (lambda x: f"((float){x})")
            if which == "ns":
                if cast is None:
                    lg = P.gA
                else:           # (the part's own gathered lanes, gpu_frames4: A indices inl4)
                    i4 = _np(g["inl4"])
                    lg = lambda l, i4=i4: P.gA(int(i4[l]))
            else:
                ih, ii = _np(g["g4"]["home"]), _np(g["g4"]["idx"])
                lg = lambda l, ih=ih, ii=ii: P.g_home(ih[l], ii[l])
            oh, oi = _np(g["out4"]["home"]), _np(g["out4"]["idx"])
            Win = _Map(g["Win4"])
            Wg = _Map(g["Wg4"]) if g["Wg4"] is not None else None
            kind, swrow = _kinds(g)
            sinkm = {int(i): _Map(Ks) for i, Ks in (g["sinks4"] or ())}
            comp = set()
            Cl = lp(C)
            if cast is not None and ctl.get("c32_bad"):     # (negative control) the float32 part's round constant doubled
                Cl = lp(2.0 * float(C))
            for u in range(int(g["H"])):
                k = int(kind[u])
                if (k == 0 and u not in sinkm) or names[u] not in G.inc:
                    continue
                if ctl.get("dropcell") == (tag, names[u]):
                    continue                       # (negative control) one evaluated cell removed
                comp.add(u)
                h, p = f"h{li}_{t}_{u}", f"p{li}_{t}_{u}"
                if k == 0:
                    sink_unit(G, sinkm[u], lg, h, f"{li}_{t}_{u}", f"sublayer {li} unit {names[u]}")
                    continue
                G.L(f"const {Tp} {p} = {sumx(G, Win, u, lg, f'sublayer {li} unit {names[u]}', lp, cin)};")
                if k == 1:
                    G.L(f"const {Tp} {h} = ({p} < ({Tp})0) ? ({Tp})0 : {p};")
                elif k == 2:
                    G.L(f"const {Tp} {h} = {p};")
                elif k == 3:
                    G.L(f"const {Tp} a{li}_{t}_{u} = {p} + {Cl}; const {Tp} {h} = a{li}_{t}_{u} - {Cl};")
                else:
                    ge = sumx(G, Wg, int(swrow[u]), lg, f"sublayer {li} unit {names[u]} gate", lp, cin)
                    G.L(f"const {Tp} g{li}_{t}_{u} = {ge}; const {Tp} t{li}_{t}_{u} = ({Tp})1 + exp(-g{li}_{t}_{u}); "
                        f"const {Tp} s{li}_{t}_{u} = g{li}_{t}_{u} / t{li}_{t}_{u}; const {Tp} {h} = s{li}_{t}_{u} * {p};")
            parts.append((g, comp, oh, oi, t, Tp, lp, cast))
        # v2 adds part by part (upd order); a lane written by two parts gets both adds in that order.  The adds of all
        # parts follow the units of all parts: every unit above read the sublayer's input registers.
        for (g, comp, oh, oi, t, Tp, lp, cast) in parts:
            Wo = _Map(g["Wo"])
            for kk in range(int(Wo.lane.shape[0])):
                lane = P.g_home(oh[kk], oi[kk])
                if not held(G, lane):
                    continue
                terms = [(int(Wo.lane[kk, p]), float(Wo.w[kk, p])) for p in range(Wo.P)]
                if not any(w != 0.0 and u in comp for u, w in terms):
                    continue
                on = lambda u: f"h{li}_{t}_{u}" if u in comp else f"(({Tp})0)"
                e = f"({lp(Wo.w[kk, 0])} * {on(int(Wo.lane[kk, 0]))})"
                for p in range(1, Wo.P):
                    e = f"({e} + ({lp(Wo.w[kk, p])} * {on(int(Wo.lane[kk, p]))}))"
                declare(G, lane)
                if cast is None:
                    G.L(f"{{ const {T} o_ = {e}; x{lane} = x{lane} + o_; }}")
                else:
                    G.L(f"{{ const {Tp} o_ = {e}; x{lane} = x{lane} + ({T})o_; }}")

    def sink_unit(G, Ks, lg, h, tg, what):
        """a sink cell (core.py: h = 1 / (1 + sum_j exp(k_j)), the log-sink reciprocal) with gpu_frames2._ffn's
        arithmetic:  lg_j = the key sums;  m = max(max_j lg_j, 0);  h = exp(-m) / (exp(-m) + SUM_j exp(lg_j - m)),
        SUM in the order of torch's CUDA reduction over the key dimension of a chunk with at least two step rows
        (aten/src/ATen/native/cuda/Reduce.cuh thread_reduce_impl, vt0 = 4: four running sums over j mod 4, each
        started at the identity 0, combined left to right) -- established by test against torch.sum on this box
        (analysis/doom_netspeed/r13/sink_order.py) and compared bit for bit by the gate.  Premise (-> fail): every key
        sum finite (a NaN would propagate in torch.max; here the comparisons would drop it)."""
        nk = int(Ks.lane.shape[0])
        assert nk == 8, f"{what}: {nk} sink keys (the summation order is established for 8)"
        for j in range(nk):
            G.L(f"const {T} lg{tg}_{j} = {sumx(G, Ks, j, lg, what + ' key')};")
        fin = " && ".join(f"isfinite(lg{tg}_{j})" for j in range(nk))
        G.L(f"if (!({fin})) atomicOr(fail, 1);")
        G.L(f"{T} m{tg} = lg{tg}_0;")
        for j in range(1, nk):
            G.L(f"if (lg{tg}_{j} > m{tg}) m{tg} = lg{tg}_{j};")
        G.L(f"if (m{tg} < ({T})0) m{tg} = ({T})0;")
        for j in range(nk):
            G.L(f"const {T} e{tg}_{j} = exp(lg{tg}_{j} - m{tg});")
        acc = [f"(({T})0)"] * 4
        order = ctl.get("sink_order", "vt4")       # (negative control: "seq" = a plain left-to-right sum)
        if order == "vt4":
            for j in range(nk):
                acc[j % 4] = f"({acc[j % 4]} + e{tg}_{j})"
            ssum = f"((({acc[0]} + {acc[1]}) + {acc[2]}) + {acc[3]})"
        else:
            ssum = f"(({T})0)"
            for j in range(nk):
                ssum = f"({ssum} + e{tg}_{j})"
        G.L(f"const {T} em{tg} = exp(-m{tg}); const {T} ss{tg} = {ssum}; const {T} {h} = em{tg} / (em{tg} + ss{tg});")

    def head_out_lanes(hd):
        o4 = hd["out4"]
        oh, oi = _np(o4["home"]), _np(o4["idx"])
        return [P.g_home(oh[k], oi[k]) for k in range(len(oi))]

    def head_add(G, hd, oexpr, cond):
        O = _Map(hd["O"])
        lanes = head_out_lanes(hd)
        ks = [k for k in range(int(O.lane.shape[0])) if held(G, lanes[k])]
        if not ks:
            return
        for k in ks:
            declare(G, lanes[k])
        G.L(f"if ({cond}) {{")
        for k in ks:
            e = f"({lit(O.w[k, 0])} * {oexpr(int(O.lane[k, 0]))})"
            for p in range(1, O.P):
                e = f"({e} + ({lit(O.w[k, p])} * {oexpr(int(O.lane[k, p]))}))"
            G.L(f"  x{lanes[k]} = x{lanes[k]} + {e};")
        G.L("}")

    def kv_map(G, n, which, lg_init=None):
        """K4 / V4 of head n over the row's registers: list of expressions"""
        hd = P.heads[n][1]
        m = _Map(hd[which])
        return [sumx(G, m, r, P.gA, f"{n} {which}") for r in range(int(m.lane.shape[0]))]

    def kv_from_token(n, which, tv, pmv):
        """K4 / V4 of head n for a row given only its token / position (the map reads embedding lanes only)"""
        hd = P.heads[n][1]
        m = _Map(hd[which])
        out_ = []
        for r in range(int(m.lane.shape[0])):
            def ref(a):
                g = P.gA(a)
                v = f"ETe[(int64_t){ekey[g]} * {V} + {tv}]" if g in ekey else f"(({T})0)"
                return f"({v} + ({T}){pmv})" if (xpos is not None and g == xpos) else v
            e = f"({lit(m.w[r, 0])} * {ref(int(m.lane[r, 0]))})"
            for p in range(1, m.P):
                e = f"({e} + ({lit(m.w[r, p])} * {ref(int(m.lane[r, p]))}))"
            if m.b is not None:
                e = f"({e} + {lit(m.b[r])})"
            out_.append(e)
        return out_

    emb_lanes = set(P.name[g] for g in ekey) | ({P.name[xpos]} if xpos is not None else set())

    def token_only(n, Lw):
        """head n's V at the winner row (class of local Lw) is a function of its token / position alone: every lane its
        V map reads is an embedding / position lane with no evaluated writer before the head's sublayer"""
        li = P.heads[n][0]
        c = P.lcls[Lw % 35]
        rds = P.kv_reads(n, "V4")
        if not rds <= emb_lanes:
            return False
        al = set(c["needed"]) if Lw % 35 else P.e_needed
        for l2 in range(li):
            for x in P.cells[l2]:
                if x["name"] in al and (x["writes"] & rds):
                    return False
        return True

    wsites = {}            # (head slot, d0, d1) -> WT slot: the weights of in-chunk structural lookups (per chunk)

    def cq_lookup(G, n, L, kern, vsrc):
        """structural lookup of head n on the row at local L: winner (static), certificate, w; then the output adds.
        vsrc(Lw) -> C expression of the winner's V array (in-thread), or None (token recompute / cache).
        When winner and second-latest are both in the chunk the distances are static (d0 = L - Lw, d1 = L - Lw2) and
        w is the chunk's table entry WT (k11_wt: cq11 on the same operands, once per chunk); otherwise cq11 here."""
        li, hd = P.heads[n]
        hs = P.hslot[n]
        Lw, Lw2 = P.winners(n, L)
        dv = int(hd["V4"].out)
        tg = f"{n.replace('#', '_')}_{L}"
        cap = int(hd["cache"].dcap or 0)
        O = _Map(hd["O"])
        lanes = head_out_lanes(hd)
        ks = [k for k in range(int(O.lane.shape[0])) if held(G, lanes[k])]
        dims = sorted({int(O.lane[k, p]) for k in ks for p in range(O.P)})
        if not dims:
            return
        slot = wsites.setdefault((hs, L - Lw, L - Lw2), len(wsites))
        for j in dims:
            G.L(f"{T} v{tg}_{j};")
        G.L(f"{T} w{tg} = ({T})0; bool hw{tg} = true;")
        G.L(f"if (s + ({Lw}) >= 0) {{")
        src = vsrc(Lw)
        if src is not None:
            for j in dims:
                G.L(f"  v{tg}_{j} = {src}[{j}];")
        else:
            assert token_only(n, Lw), f"{n}: the V of local {Lw} is not a function of its token ({kern})"
            if "pm" in opt and pmod:
                G.L(f"  {{ const int tw_ = {tokx(Lw)}; int64_t pmw_ = pm0_ + ({Lw}); if (pmw_ < 0) pmw_ += {pmod}; "
                    f"else if (pmw_ >= {pmod}) pmw_ -= {pmod}; (void)pmw_;")
            else:
                G.L(f"  {{ const int tw_ = {tokx(Lw)}; int64_t pmw_ = p0 + s + ({Lw}); "
                    + (f"pmw_ = pmw_ % {pmod};" if pmod else "") + " (void)pmw_;")
            ex = kv_from_token(n, "V4", "tw_", "pmw_")
            for j in dims:
                G.L(f"    v{tg}_{j} = {ex[j]};")
            G.L("  }")
        G.L(f"  if (s + ({Lw2}) >= 0) w{tg} = WT[{slot}];")
        G.L(f"  else {{ const int64_t* fd_ = FD + {hs} * 4; const int64_t nc_ = fd_[3]; "
            f"if (!cq11(SC[{hs}], SCc[{hs}] != 0, ri, p0 + s + ({Lw}), nc_ >= 1, nc_ >= 1 ? ((const int64_t*)fd_[0])[nc_ - 1] : 0, "
            f"{lit(hd['rho'])}, (int64_t){cap}, {lit(U)}, &w{tg})) atomicOr(fail, 1); }}")
        G.L("} else {")
        G.L(f"  const int64_t* fd_ = FD + {hs} * 4; const int64_t nc_ = fd_[3];")
        G.L(f"  if (nc_ < 1) {{ atomicOr(fail, 1); hw{tg} = false; }} else {{")
        st = "2" if ctl.get("stale") == n else "1"
        G.L(f"    const int64_t pw_ = ((const int64_t*)fd_[0])[nc_ - {st}];")
        G.L(f"    if (pw_ != p0 + s + ({Lw})) atomicOr(fail, 1);")
        G.L(f"    const {T}* cv_ = (const {T}*)fd_[2] + (nc_ - {st}) * {dv};")
        for j in dims:
            G.L(f"    v{tg}_{j} = cv_[{j}];")
        G.L(f"    if (!cq11(SC[{hs}], SCc[{hs}] != 0, ri, pw_, nc_ >= 2, nc_ >= 2 ? ((const int64_t*)fd_[0])[nc_ - 2] : 0, "
            f"{lit(hd['rho'])}, (int64_t){cap}, {lit(U)}, &w{tg})) atomicOr(fail, 1); }}")
        G.L("}")
        if ctl.get("drophead") == (kern, L, n):
            return
        head_add(G, hd, lambda j: f"(w{tg} * v{tg}_{j})", f"hw{tg}")

    def lsm_head(G, n, kern):
        li, hd = P.heads[n]
        if "fcarry" in opt and n == P.fetch and kern != "P":
            # (opt fcarry) P's lookup of the same query: the winner's value row and weight -> the same products
            dv = int(hd["V4"].out)
            tg = n.replace("#", "_")
            camsets.add(tuple(int(x) for x in hd["cache"].cam_dims))
            G.L(f"{T} o{tg}[{dv}]; const {T}* fve_ = (const {T}*)FCV[k]; const int s{tg} = fve_ != nullptr ? 1 : 0;")
            fwx = f"FCW[k] * ({T})0.5" if ctl.get("fc_bad") else "FCW[k]"     # (negative control: the carried weight halved)
            G.L(f"if (s{tg} > 0) {{ const {T} fw_ = {fwx}; for (int j_ = 0; j_ < {dv}; j_++) o{tg}[j_] = fw_ * fve_[j_]; }}")
            if ctl.get("fc_imm"):      # (negative control: the carried immediate's low byte + 1 -- integral, premises hold)
                G.L(f"if (s{tg} > 0) o{tg}[{dv - 4}] = o{tg}[{dv - 4}] + ({T})1;")
            if ctl.get("drophead") == (kern, 0, n):
                return
            head_add(G, hd, lambda j: f"o{tg}[{j}]", f"s{tg} > 0")
            return
        Q = _Map(hd["Q4"])
        ih, ii = _np(hd["Qg"]["home"]), _np(hd["Qg"]["idx"])
        lg = lambda l: P.g_home(ih[l], ii[l])
        dk, dv = int(hd["K4"].out), int(hd["V4"].out)
        tg = n.replace("#", "_")
        G.L(f"{T} q{tg}[{dk}];")
        for j in range(dk):
            G.L(f"q{tg}[{j}] = {sumx(G, Q, j, lg, n + ' q')};")
        cq = [int(x) for x in hd["cam_q"]]
        G.L(f"{T} qa{tg}[{len(cq)}];")
        for j, d in enumerate(cq):
            G.L(f"qa{tg}[{j}] = q{tg}[{d}] * {lit(hd['qscale'])};")
        camd = tuple(int(x) for x in hd["cache"].cam_dims)
        camsets.add(camd)
        blk = P.ls_blocks[id(hd["cache"])]
        fn = "ht12" if (mem12 and hd["cache"] is P.memcache) else "lsm10"
        if "fcarry" in opt and n == P.fetch and kern == "P":
            fn = "lsm10x"
            G.L(f"const {T}* fve_ = nullptr; {T} fw_ = ({T})0;")
        G.L(f"{T} o{tg}[{dv}]; const int s{tg} = {fn}<{T}, {dk}, {dv}, {len(cq)}>(LS + {blk * NLS}, q{tg}, qa{tg}, "
            f"c_camd_{'_'.join(map(str, camd))}, ri, {lit(hd['rho'])}, (int64_t){int(hd['cache'].dcap or 0)}, {lit(U)}, "
            f"o{tg}, fail, coll" + (", &fve_, &fw_" if fn == "lsm10x" else "")
            + (", FTH, FTG, FTM" if (fn == "lsm10x" and "ftab" in opt) else "") + ");")
        if fn == "lsm10x":
            G.L(f"FCV[k] = s{tg} > 0 ? (int64_t)fve_ : (int64_t)0; FCW[k] = fw_;")
        if ctl.get("drophead") == (kern, 0, n):
            return
        head_add(G, hd, lambda j: f"o{tg}[{j}]", f"s{tg} > 0")

    def key_check(G, n):
        """support row of head n: flag exactly 1, every key dim bit-identical to the reference key"""
        hs = P.hslot[n]
        hd = P.heads[n][1]
        dk = int(hd["K4"].out)
        fdim = hd["h"].flag_dim
        kx = kv_map(G, n, "K4")
        G.L(f"{{ const {T}* kr_ = (const {T}*)FD[{hs} * 4 + 1] + (FD[{hs} * 4 + 3] - 1) * {dk}; bool ok_ = FD[{hs} * 4 + 3] >= 1;")
        for r, e in enumerate(kx):
            chk = f" ok_ = ok_ && v_ == ({T})1;" if r == fdim else ""
            G.L(f"  {{ const {T} v_ = {e}; ok_ = ok_ && v_ == kr_[{r}];{chk} }}")
        G.L("  if (!ok_) atomicOr(fail, 1); }")

    def window_v(G, n, L, vexpr_list):
        """the commit's entry of head n: the V of its last support row in the chunk"""
        hs = P.hslot[n]
        G.L(f"if (rr == LR[{hs}]) {{")
        for j, e in enumerate(vexpr_list):
            G.L(f"  WB[{hs} * WBW + {j}] = {e};")
        G.L("}")

    def unembed(G, cls_rec, predv):
        cand_t = set(cls_rec["unembed_candidates"])
        cj = [j for j in range(len(oid)) if int(oid[j]) in cand_t]
        assert cj
        Pp = lane_u.shape[1]

        def ex(j):
            e = f"({lit(w_u[j, 0])} * {rd(G, P.gA(int(lane_u[j, 0])), w_u[j, 0], 'unembed')})"
            for p in range(1, Pp):
                e = f"({e} + ({lit(w_u[j, p])} * {rd(G, P.gA(int(lane_u[j, p])), w_u[j, p], 'unembed')}))"
            if b_u is not None:
                e = f"({e} + {lit(b_u[j])})"
            return e
        for j in cj:                       # (declare every lane read before any block opens)
            for p in range(Pp):
                if float(w_u[j, p]) != 0.0:
                    rd(G, P.gA(int(lane_u[j, p])), w_u[j, p], "unembed")
        G.L("int bi;")
        if len(cj) == 1:
            G.L(f"bi = {int(oid[cj[0]])};")
        elif qg is not None and set(qg[4].tolist()) <= set(cj):
            ql, kmin, kmax, X0, posq = qg
            qs = set(int(x) for x in posq.tolist())
            rest = [j for j in cj if j not in qs]
            xq = rd(G, P.gA(int(ql)), 1.0, "unembed")
            G.L(f"if ({xq} == {RINT}({xq}) && {FABS}({xq}) <= ({T}){X0}) {{")
            G.L(f"  int ks = (int){xq}; ks = ks < {kmin} ? {kmin} : (ks > {kmax} ? {kmax} : ks);")
            G.L(f"  const {T} vq = (({T})(2 * ks) * {xq}) + ({T})(-(ks * ks));")
            G.L(f"  const int jq = c_posq11[ks - {kmin}];")
            if rest:
                G.L(f"  {T} best = {ex(rest[0])}; int bj = {rest[0]}; bool bnan = best != best;")
                for j in rest[1:]:
                    G.L(f"  if (!bnan) {{ const {T} v = {ex(j)}; if (v != v) {{ bj = {j}; bnan = true; }} "
                        f"else if (v > best) {{ best = v; bj = {j}; }} }}")
                G.L("  if (!bnan && (vq > best || (vq == best && jq < bj))) bj = jq;")
            else:
                G.L("  int bj = jq;")
            G.L("  bi = c_oid11[bj];")
            G.L("} else {")
            G.L(f"  {T} best = {ex(cj[0])}; bi = {int(oid[cj[0]])}; bool bnan = best != best;")
            for j in cj[1:]:
                G.L(f"  if (!bnan) {{ const {T} v = {ex(j)}; if (v != v) {{ bi = {int(oid[j])}; bnan = true; }} "
                    f"else if (v > best) {{ best = v; bi = {int(oid[j])}; }} }}")
            G.L("}")
        else:
            G.L(f"{{ {T} best = {ex(cj[0])}; bi = {int(oid[cj[0]])}; bool bnan = best != best;")
            for j in cj[1:]:
                G.L(f"  if (!bnan) {{ const {T} v = {ex(j)}; if (v != v) {{ bi = {int(oid[j])}; bnan = true; }} "
                    f"else if (v > best) {{ best = v; bi = {int(oid[j])}; }} }}")
            G.L("}")
        G.L(f"{predv} = bi;")

    def emit_pred(G, rrv, L=None):
        """prediction of row rr (= s + L): store (record / gate mode) and compare with the draft's next token"""
        G.L(f"if (PRED) PRED[{rrv}] = (int16_t)bi;")
        nx = f"TOKV({rrv} + 1)" if ("tok" not in opt or L is None) else tokx(L + 1)
        G.L(f"{{ const int ex_ = {nx}; if (EXPv && bi != ex_) atomicMin(MM, (unsigned long long)({rrv})); }}")

    def later_writers(allowed, lo):
        """lanes some allowed cell writes at a sublayer >= lo (a kernel ending at lo does not hold their final value)"""
        return {l for li in range(lo, P.nsub) for x in P.cells[li] if x["name"] in allowed for l in x["writes"]}

    def rec_store(G, recv, rrv, exclude=frozenset()):
        """(instrumented build) every lane the row holds whose FINAL value this kernel has: the gate compares them with
        v2's residual bit for bit"""
        if not record:
            return
        lanes = []
        for g in sorted(G.decl):
            n = P.name[g]
            if (n in G.need or n in P.role_lanes) and n not in exclude:
                lanes.append(g)
                G.L(f"if ({recv}) {recv}[(int64_t){g} * N + {rrv}] = x{g};")
        G.recorded = [P.name[g] for g in lanes]

    def row_open(G, L):
        G.L(f"// ---- local {L} ({P.lay[L]})")
        G.L(f"if (s + {L} >= 0 && s + {L} < N) {{")
        G.ind += "  "
        G.L(f"const int64_t rr = s + {L}; const int t = {tokx(L) if 'tok' in opt else 'TOKV(rr)'}; const int64_t ri = p0 + rr;")
        if "pm" in opt and pmod:
            G.L(f"int64_t pm = pm0_ + {L}; if (pm >= {pmod}) pm -= {pmod}; (void)pm;")
        else:
            G.L("int64_t pm = ri; " + (f"pm = pm % {pmod};" if pmod else "") + " (void)pm;")

    def row_close(G):
        G.ind = G.ind[:-2]
        G.L("}")

    def role_check(G, L):
        c = P.lcls[L]
        if P.front_mode == "reduced":
            # proofs/check_front11.py: marker weight exactly 1, P - PM == d (or d - POS_MOD), token in the class's set
            # => every role lane is the one-hot of the class (the literals G.consts)
            t_, d_ = c["role_lane"].split("_")[1], int(c["role_lane"].split("_")[2])
            wv = f"w{P.marker.replace('#', '_')}_{L}"
            xp, xpm = rd(G, spec.lanes["P"], 1.0, "role check"), rd(G, spec.lanes["PM"], 1.0, "role check")
            xlt = rd(G, spec.lanes["LT_" + t_], 1.0, "role check")
            G.L(f"{{ const {T} dl_ = {xp} - {xpm}; bool ok_ = {wv} == ({T})1 && {xlt} == ({T})1 && "
                f"(dl_ == ({T}){d_} || dl_ == ({T}){d_ - int(pmod)});")
            G.L(f"  ok_ = ok_ && t >= 0 && t < {V} && ((c_tok11[{L}][t >> 5] >> (t & 31)) & 1u);")
            G.L("  if (!ok_) atomicOr(fail, 1); }")
            return
        refs = [(l, rd(G, spec.lanes[l], 1.0, 'role check')) for l in P.role_lanes]
        G.L("{ bool ok_ = true;")
        for l, x in refs:
            v = "1" if l == c["role_lane"] else "0"
            G.L(f"  ok_ = ok_ && ({x} == ({T}){v});")
        G.L(f"  ok_ = ok_ && t >= 0 && t < {V} && ((c_tok11[{L}][t >> 5] >> (t & 31)) & 1u);")
        G.L("  if (!ok_) atomicOr(fail, 1); }")

    def opc_class(G):
        refs = {l: rd(G, spec.lanes[l], 1.0, 'opcode class') for l in opcl}
        G.L("{ bool ok_ = true; int k_ = -1;")
        for l in opcl:
            G.L(f"  {{ const {T} v = {refs[l]}; if (v == ({T})1) {{ if (k_ >= 0) "
                f"ok_ = false; k_ = {fam.get(l, GENERIC)}; }} else if (v != ({T})0) ok_ = false; }}")
        G.L(f"  CLS[k] = (ok_ && k_ >= 0) ? (uint8_t)k_ : (uint8_t){GENERIC}; }}")

    # shared V arrays (outer scope of a thread): in-thread winners' V (P: marker / MEM gathers; M: emission)
    def outer_name(n, Lw):
        return f"ov_{n.replace('#', '_')}_{Lw}"

    # ================================================================== kernel P
    pk = []
    # which (head, winner local) pairs a later P-row reads in-thread
    p_reads = {}       # (n, Lw) -> dv
    for L in range(1, 35):
        inc = P.P_rows[L]["inc"]
        for n in P.sheads:
            if n in inc and P.heads[n][0] < P.P_rows[L]["hi"]:
                Lw, _ = P.winners(n, L)
                if Lw >= 1:
                    p_reads[(n, Lw)] = int(P.heads[n][1]["V4"].out)
    # step row: structural heads read before F+1 (gathers of the previous frame, marker itself)
    for n in P.sheads:
        if n in P.P_step["inc"]:
            Lw, _ = P.winners(n, 0)
            if Lw == 0:
                p_reads[(n, 0)] = int(P.heads[n][1]["V4"].out)
    bf_dv = int(P.heads[P.bytef][1]["V4"].out)
    for (n, Lw), dv in sorted(p_reads.items()):
        pk.append(f"  {T} {outer_name(n, Lw)}[{dv}];")
    pk.append(f"  {T} ov_bytef[{bf_dv}]; bool hv_bytef = false;")

    def p_capture(G, L, li):
        """at sublayer li of row L (P): the V of every head at li that a later P-row reads from this row"""
        for (n, Lw), dv in sorted(p_reads.items()):
            if Lw == L and P.heads[n][0] == li:
                for j, e in enumerate(kv_map(G, n, "V4")):
                    G.L(f"{outer_name(n, Lw)}[{j}] = {e};")

    def vsrc_p(n):
        return lambda Lw: outer_name(n, Lw) if (n, Lw) in p_reads else None

    # ---- step row in P
    pcon = (lambda c: {}) if P.front_mode == "full" else P.consts
    G = _Row(P, P.P_step["inc"], P.P_step["need"], pcon(P.end), "  ", pack_all=True)
    row_open(G, 0)
    for li in range(0, P.F + 1):
        Lr = R.L[li]
        p_capture(G, 0, li)
        if Lr is not None and Lr["kind"] == "attn":
            for hd in Lr["heads"]:
                n = hd["h"].name
                if n not in G.inc:
                    continue
                if n in P.hslot:
                    cq_lookup(G, n, 0, "P", vsrc_p(n))
                else:
                    lsm_head(G, n, "P")
        elif Lr is not None:
            ffn(G, li, True, "P:0")
        if li == P.step_ready:
            role_check(G, 0)
    opc_class(G)
    for n in P.end["support"]:
        key_check(G, n)
    vb = kv_map(G, P.bytef, "V4")
    for j, e in enumerate(vb):
        G.L(f"ov_bytef[{j}] = {e};")
    G.L("hv_bytef = true;")
    window_v(G, P.bytef, 0, [f"ov_bytef[{j}]" for j in range(bf_dv)])
    mk = [n for n in P.end["support"] if P.heads[n][0] == 0]
    for n in mk:
        window_v(G, n, 0, kv_map(G, n, "V4"))
    rec_store(G, "RECP", "rr", later_writers(P.e_needed, P.F + 1))
    P.rec_P_step = G.recorded if record else None
    row_close(G)
    pk += G.lines
    # ---- byte rows in P
    mem_dk = int(P.heads[P.memown][1]["K4"].out)
    mem_dv = int(P.heads[P.memown][1]["V4"].out)
    for L in range(1, 35):
        c = P.lcls[L]
        pr = P.P_rows[L]
        G = _Row(P, pr["inc"], pr["need"], pcon(c), "  ")
        row_open(G, L)
        for li in range(0, pr["hi"] + 1):
            p_capture(G, L, li)
            if li == pr["hi"]:
                break
            Lr = R.L[li]
            if Lr is not None and Lr["kind"] == "attn":
                for hd in Lr["heads"]:
                    n = hd["h"].name
                    if n == P.bytef and n in G.inc:
                        # the BYTEF head: winner = the thread's own step row (P computed its V) or the cache
                        Lw, Lw2 = P.winners(n, L)
                        assert Lw == 0
                        cq_lookup(G, n, L, "P", lambda Lw_: "ov_bytef")
                        continue
                    if n not in G.inc or n not in P.hslot:
                        continue
                    cq_lookup(G, n, L, "P", vsrc_p(n))
            elif Lr is not None:
                ffn(G, li, False, f"P:{L}")
            if li == P.step_ready:
                role_check(G, L)
        for n in sorted(P.support[L]):
            if n in P.hslot:
                key_check(G, n)
                if P.heads[n][0] <= 8:
                    window_v(G, n, L, kv_map(G, n, "V4"))
        if P.memown in P.support[L]:
            j = L - 31
            assert 0 <= j < 4, L
            hd = P.heads[P.memown][1]
            fdim = hd["h"].flag_dim
            ks = kv_map(G, P.memown, "K4")
            vs = kv_map(G, P.memown, "V4")
            G.L(f"{{ const int64_t sl_ = k * 4 + {j};")
            for r, e in enumerate(ks):
                G.L(f"  {{ const {T} v_ = {e}; OVK[sl_ * {mem_dk} + {r}] = v_; }}")
            for r, e in enumerate(vs):
                G.L(f"  {{ const {T} v_ = {e}; OVV[sl_ * {mem_dv} + {r}] = v_; }}")
            G.L(f"  const {T} f_ = OVK[sl_ * {mem_dk} + {fdim}];")
            G.L(f"  if (f_ != ({T})0 && f_ != ({T})1) atomicOr(fail, 1);")
            drop = " && !(k == 0)" if ctl.get("dropov") else ""
            G.L(f"  OVP[sl_] = ri; OVF[sl_] = (f_ == ({T})1{drop}) ? 1 : 0; }}")
        rec_store(G, "RECP", "rr", later_writers(set(c["needed"]), pr["hi"]))
        row_close(G)
        pk += G.lines
    # the memory slots of rows outside the chunk: flag 0
    pk_pre = ["  for (int j_ = 0; j_ < 4; j_++) OVF[k * 4 + j_] = 0;"]
    common = (f"const int16_t* __restrict__ CTX, const int16_t* __restrict__ TD, const uint32_t* __restrict__ RC, "
              f"const uint32_t* __restrict__ PRC, int64_t NREC, int RMODE, int64_t N, int64_t NT, int64_t c0, int64_t p0, const {T}* __restrict__ ETe, "
              f"const int64_t* __restrict__ FD, const {T}* __restrict__ SC, const uint8_t* __restrict__ SCc, "
              f"const int64_t* __restrict__ LS, const int64_t* __restrict__ LR, {T}* __restrict__ WB, int64_t WBW, "
              f"const {T}* __restrict__ WT, "
              f"int32_t* __restrict__ fail, int32_t* __restrict__ coll"
              + (f", int64_t* __restrict__ FCV, {T}* __restrict__ FCW" if "fcarry" in opt else "")
              + (", const int64_t* __restrict__ FTH, const int32_t* __restrict__ FTG, int64_t FTM" if "ftab" in opt else ""))
    kp = ([f"__global__ void __launch_bounds__(128) k11_pre({common}, uint8_t* __restrict__ CLS, int64_t* __restrict__ OVP, "
           f"{T}* __restrict__ OVK, {T}* __restrict__ OVV, uint8_t* __restrict__ OVF, {T}* __restrict__ RECP) {{",
           "  const int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;", "  if (k >= NT) return;",
           "  const int64_t s = c0 + 35 * k;", f"  CLS[k] = (uint8_t){GENERIC};"]
          + (["  if (RMODE && c0 != 0) { atomicOr(fail, 1); return; }"] if "tok" in opt else [])
          + (["  const int64_t pm0_ = (((p0 + s) % (int64_t)PMODV) + (int64_t)PMODV) % (int64_t)PMODV;".replace("PMODV", str(pmod))] if ("pm" in opt and pmod) else [])
          + (["  FCV[k] = 0; FCW[k] = 0;"] if "fcarry" in opt else []) + pk_pre + pk + ["}", ""])

    # ================================================================== kernel M
    mk_ = []
    em_dv = int(P.heads[P.emis][1]["V4"].out)
    mk_.append(f"  {T} ov_emis[{em_dv}];")
    mk_.append("  bool hstep = s >= 0;")
    # step row: per opcode class
    cases = []
    for oc in P.allc:
        st = P.MT_step[oc["id"]]
        G = _Row(P, st["incM"], st["needM"], P.consts(P.end), "    ", pack_all=True)
        G.L(f"const int64_t rr = s; const int t = {tokx(0) if 'tok' in opt else 'TOKV(rr)'}; const int64_t ri = p0 + rr;")
        G.L("int64_t pm = pm0_; (void)pm;" if ("pm" in opt and pmod) else
            "int64_t pm = ri; " + (f"pm = pm % {pmod};" if pmod else "") + " (void)pm;")
        for li in range(0, P.Be):
            Lr = R.L[li]
            if Lr is not None and Lr["kind"] == "attn":
                for hd in Lr["heads"]:
                    n = hd["h"].name
                    if n not in G.inc:
                        continue
                    if n in P.hslot:
                        Lw, _ = P.winners(n, 0)
                        assert Lw < 0 or Lw == 0, (n, Lw)
                        if Lw == 0:
                            # the step row's own marker entry: V from its own token
                            cq_lookup(G, n, 0, f"M:{oc['name']}", lambda Lw_: None)
                        else:
                            cq_lookup(G, n, 0, f"M:{oc['name']}", lambda Lw_: None)
                    else:
                        lsm_head(G, n, f"M:{oc['name']}")
            elif Lr is not None:
                ffn(G, li, True, f"step:{oc['name']}")
        # the emission entry (V at the emission head's sublayer input)
        if ctl.get("emis_bad") and oc["name"] == ctl.get("emis_bad"):
            pass
        for j, e in enumerate(kv_map(G, P.emis, "V4")):
            G.L(f"ov_emis[{j}] = {e};")
        for g in st["carry"]:
            gl = spec.lanes[g]
            declare(G, gl)
            G.L(f"CY[(int64_t){st['carry'].index(g)} * NT + k] = x{gl};")
        rec_store(G, "RECM", "rr", later_writers(P.allowed(P.end, oc), P.Be))
        cases.append((oc["id"], G.lines))
    mk_.append("  if (hstep) {")
    mk_.append("    switch ((int)CLS[k]) {")
    for cid, lines in cases:
        mk_.append(f"    case {cid}: {{")
        mk_ += ["  " + x for x in lines]
        mk_.append("      break; }")
    mk_.append("    default: atomicOr(fail, 1); break;")
    mk_.append("    }")
    # the emission entry's premise (round 6): integral values in [0, 255] / {0, 1}
    prem = {}
    for ch in R._v8checks:
        if ch["head"] == P.emis:
            prem[int(ch["vdim"])] = (float(ch["lo"]), float(ch["hi"]))
    for j in range(em_dv):
        if j in prem:
            lo, hi = prem[j]
            mk_.append(f"    if (!(ov_emis[{j}] >= ({T}){lo!r} && ov_emis[{j}] <= ({T}){hi!r} && ov_emis[{j}] == {RINT}(ov_emis[{j}]))) "
                       f"atomicOr(fail, 1);")
    mk_.append(f"    if (s == LR[{P.hslot[P.emis]}]) for (int j_ = 0; j_ < {em_dv}; j_++) WB[{P.hslot[P.emis]} * WBW + j_] = ov_emis[j_];")
    mk_.append("  }")
    if msplit:
        mk_.append(f"  if (hstep) for (int j_ = 0; j_ < {em_dv}; j_++) CY[(int64_t)({P.ncarry} + j_) * NT + k] = ov_emis[j_];")
    bk_ = []
    nrow_lines = {}
    # byte rows: prediction
    for L in range(1, 35):
        c = P.lcls[L]
        mr = P.M_rows[L]
        G = _Row(P, mr["inc"], mr["need"], P.consts(c), "  ")
        row_open(G, L)
        for li in range(0, P.nsub):
            Lr = R.L[li]
            if Lr is not None and Lr["kind"] == "attn":
                for hd in Lr["heads"]:
                    n = hd["h"].name
                    if n not in G.inc:
                        continue
                    assert n in P.hslot, (L, n)
                    if n == P.emis:
                        cq_lookup(G, n, L, "M", lambda Lw_: "ov_emis")
                    else:
                        cq_lookup(G, n, L, "M", lambda Lw_: None)
            elif Lr is not None:
                ffn(G, li, False, f"M:{L}")
        if P.halt in P.support[L]:
            vh = kv_map(G, P.halt, "V4")
            assert len(vh) == 1
            G.L(f"HV[k] = {vh[0]};")
            window_v(G, P.halt, L, vh)
        unembed(G, c, "bi")
        emit_pred(G, "rr", L)
        rec_store(G, "RECM", "rr")
        row_close(G)
        if msplit:
            nrow_lines[L] = G.lines
        else:
            mk_ += G.lines
    kb = []
    if msplit:
        # contiguous groups of byte rows, balanced by generated line count
        tot = sum(len(v) for v in nrow_lines.values())
        grp, acc, gi = {}, 0, 0
        for L in range(1, 35):
            if acc >= (gi + 1) * tot / msplit and gi < msplit - 1:
                gi += 1
            grp[L] = gi
            acc += len(nrow_lines[L])
        bk_.append(f"  {T} ov_emis[{em_dv}];")
        bk_.append(f"  if (s >= 0) for (int j_ = 0; j_ < {em_dv}; j_++) ov_emis[j_] = CY[(int64_t)({P.ncarry} + j_) * NT + k];")
        bk_.append("  switch ((int)blockIdx.y) {")
        for g_ in range(msplit):
            bk_.append(f"  case {g_}: {{")
            for L in range(1, 35):
                if grp[L] == g_:
                    bk_ += nrow_lines[L]
            bk_.append("    break; }")
        bk_.append("  }")
        P.msplit_groups = grp
        kb = ([f"__global__ void __launch_bounds__(128) k11_bytes({common}, const uint8_t* __restrict__ CLS, "
               f"const int64_t* __restrict__ ORD, {T}* __restrict__ CY, {T}* __restrict__ HV, int16_t* __restrict__ PRED, "
               f"unsigned long long* __restrict__ MM, int EXPv, {T}* __restrict__ RECM) {{",
               "  const int64_t k = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;", "  if (k >= NT) return;",
               "  const int64_t s = c0 + 35 * k;"] + bk_ + ["}", ""])
    km = ([f"__global__ void __launch_bounds__(128) k11_main({common}, const uint8_t* __restrict__ CLS, "
           f"const int64_t* __restrict__ ORD, {T}* __restrict__ CY, {T}* __restrict__ HV, int16_t* __restrict__ PRED, "
           f"unsigned long long* __restrict__ MM, int EXPv, {T}* __restrict__ RECM) {{",
           "  const int64_t j0 = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;", "  if (j0 >= NT) return;",
           "  const int64_t k = ORD[j0];", "  const int64_t s = c0 + 35 * k;"]
          + (["  if (RMODE && c0 != 0) { atomicOr(fail, 1); return; }"] if "tok" in opt else [])
          + (["  const int64_t pm0_ = (((p0 + s) % (int64_t)PMODV) + (int64_t)PMODV) % (int64_t)PMODV;".replace("PMODV", str(pmod))] if ("pm" in opt and pmod) else []) + mk_ + ["}", ""])

    # ================================================================== kernel T
    tk = []
    cases = []
    for oc in P.allc:
        st = P.MT_step[oc["id"]]
        G = _Row(P, st["incT"], st["needT"], P.consts(P.end), "    ", pack_all=True)
        G.L(f"const int64_t rr = s; const int t = {tokx(0) if 'tok' in opt else 'TOKV(rr)'}; const int64_t ri = p0 + rr;")
        G.L("int64_t pm = pm0_; (void)pm;" if ("pm" in opt and pmod) else
            "int64_t pm = ri; " + (f"pm = pm % {pmod};" if pmod else "") + " (void)pm;")
        for g in st["carry"]:
            gl = spec.lanes[g]
            G.decl.add(gl)
            G.L(f"{T} x{gl} = CY[(int64_t){st['carry'].index(g)} * NT + k];")
        for li in range(P.Be, P.nsub):
            Lr = R.L[li]
            if Lr is not None and Lr["kind"] == "attn":
                for hd in Lr["heads"]:
                    n = hd["h"].name
                    if n not in G.inc:
                        continue
                    assert n == P.halt, n
                    Lw, _ = P.winners(n, 0)
                    assert Lw == -1
                    cq_lookup(G, n, 0, f"T:{oc['name']}", lambda Lw_: "hvp_")
            elif Lr is not None:
                ffn(G, li, True, f"tail:{oc['name']}")
        unembed(G, P.end, "bi")
        emit_pred(G, "rr", 0)
        rec_store(G, "RECM", "rr")
        cases.append((oc["id"], G.lines))
    tk.append(f"  if (s < 0) return;")
    tk.append(f"  {T} hvp_[1]; hvp_[0] = (k >= 1 && s - 1 >= 0) ? HV[k - 1] : ({T})0;")
    tk.append("  switch ((int)CLS[k]) {")
    for cid, lines in cases:
        tk.append(f"  case {cid}: {{")
        tk += lines
        tk.append("    break; }")
    tk.append("  default: atomicOr(fail, 1); break;")
    tk.append("  }")
    kt = ([f"__global__ void __launch_bounds__(128) k11_tail({common}, const uint8_t* __restrict__ CLS, "
           f"const int64_t* __restrict__ ORD, const {T}* __restrict__ CY, const {T}* __restrict__ HV, int16_t* __restrict__ PRED, "
           f"unsigned long long* __restrict__ MM, int EXPv, {T}* __restrict__ RECM) {{",
           "  const int64_t j0 = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;", "  if (j0 >= NT) return;",
           "  const int64_t k = ORD[j0];", "  const int64_t s = c0 + 35 * k;"]
          + (["  if (RMODE && c0 != 0) { atomicOr(fail, 1); return; }"] if "tok" in opt else [])
          + (["  const int64_t pm0_ = (((p0 + s) % (int64_t)PMODV) + (int64_t)PMODV) % (int64_t)PMODV;".replace("PMODV", str(pmod))] if ("pm" in opt and pmod) else []) + tk + ["}", ""])

    # ================================================================== kernel I (v14: input rows, own module)
    if in14:
        from .gen14 import IN_CAP, in_plan
        ip = in_plan(P)
        P.in14 = ip
        G = _Row(P, ip["inc"], ip["need"], {}, "  ")
        G.L("const int64_t rr = i; const int64_t N = n; (void)N;")
        G.L("int64_t pm = ri; " + (f"pm = pm % {pmod};" if pmod else "") + " (void)pm;")
        qoff = 0
        allns = {x["name"] for row in P.cells for x in row if not x["step"]}
        for li in range(0, ip["hi"]):
            Lr = R.L[li]
            if Lr is not None and Lr["kind"] == "attn":
                for hd in Lr["heads"]:
                    n = hd["h"].name
                    if n not in G.inc:
                        continue
                    slot = ip["heads"].index(n)
                    dk, dv = int(hd["K4"].out), int(hd["V4"].out)
                    qoff = sum(int(P.heads[m][1]["K4"].out) for m in ip["heads"][:slot])
                    tg = "i" + n.replace("#", "_")
                    cap = int(hd["cache"].dcap or 0)
                    O = _Map(hd["O"])
                    lanes = head_out_lanes(hd)
                    ks = [k for k in range(int(O.lane.shape[0])) if held(G, lanes[k])]
                    dims = sorted({int(O.lane[k, p]) for k in ks for p in range(O.P)})
                    if not dims:
                        continue
                    for j in dims:
                        G.L(f"{T} v{tg}_{j} = ({T})0;")
                    G.L(f"{T} w{tg} = ({T})0; bool hw{tg} = false;")
                    # k_lookup_rows_add7's rule on the head's committed cache: the latest entry <= ri (none: nothing is
                    # added), its exact_dot score, the uniform-key certificate with the entry before it, softmax1 weight
                    G.L(f"{{ const int64_t* fd_ = FDI + {slot} * 4; const int64_t nc_ = fd_[3];")
                    G.L(f"  if (nc_ > {IN_CAP}) atomicOr(fail, 1);")
                    G.L("  else if (nc_ >= 1) {")
                    G.L(f"    const int64_t* cp_ = (const int64_t*)fd_[0]; const {T}* ck_ = (const {T}*)fd_[1]; "
                        f"const {T}* cv_ = (const {T}*)fd_[2];")
                    G.L("    bool srt_ = true; for (int64_t a_ = 1; a_ < nc_; a_++) srt_ = srt_ && cp_[a_ - 1] < cp_[a_];")
                    G.L("    int64_t e_ = nc_ - 1; while (e_ >= 0 && cp_[e_] > ri) e_--;")
                    G.L("    if (!srt_) atomicOr(fail, 1);")
                    G.L("    else if (e_ >= 0) {")
                    G.L(f"      {T} s_; const bool c_ = exact_dot10<{T}>(ck_ + e_ * {dk}, QCI + {qoff}, {dk}, s_);")
                    G.L("      bool uni_ = true;")
                    G.L(f"      if (e_ >= 1) for (int64_t a_ = 0; a_ < nc_; a_++) for (int j_ = 0; j_ < {dk}; j_++) "
                        f"uni_ = uni_ && !(ck_[a_ * {dk} + j_] != ck_[j_]);")
                    wexpr = f"&w{tg}"
                    G.L(f"      if (!uni_ || !cq11(s_, c_, ri, cp_[e_], e_ >= 1, e_ >= 1 ? cp_[e_ - 1] : (int64_t)0, "
                        f"{lit(hd['rho'])}, (int64_t){cap}, {lit(U)}, {wexpr})) atomicOr(fail, 1);")
                    # v2 skips a far head (gpu_frames2._far: its best logit below -Uflow minus a margin; Uflow > 103.9):
                    # skipping and evaluating agree bit for bit iff the weight is exactly 0 then (no lane is ever -0:
                    # check_in14 I4).  A logit below -100 with a non-zero weight -> the premise fails (dense path); a
                    # logit >= -100 is never far.
                    G.L(f"      else {{ int64_t d0_ = ri - cp_[e_]; if ({cap} > 0 && d0_ > (int64_t){cap}) d0_ = (int64_t){cap};")
                    G.L(f"        const {T} l0_ = s_ - {lit(hd['rho'])} * ({T})d0_;")
                    # (float64: Uflow > 740, the bound -700 -- check_in14 I5 checks the pair for the build's type)
                    G.L(f"        if (l0_ < ({T})-{IN_FAR[T]} && w{tg} != ({T})0) atomicOr(fail, 1);")
                    G.L(f"        hw{tg} = true;")
                    for j in dims:
                        G.L(f"        v{tg}_{j} = cv_[e_ * {dv} + {j}];")
                    G.L("      }")
                    G.L("    }")
                    G.L("  }")
                    G.L("}")
                    if ctl.get("in_w") == n:           # (negative control) the weight halved
                        G.L(f"w{tg} = w{tg} * ({T})0.5;")
                    if ctl.get("in_drophead") == n:    # (negative control) the head's output not added
                        continue
                    head_add(G, hd, lambda j, tg=tg: f"(w{tg} * v{tg}_{j})", f"hw{tg}")
            elif Lr is not None:
                ffn(G, li, False, "IN")
        # the row is no step row and no support row of a structural head: every role lane exactly 0
        refs = [rd(G, spec.lanes[l], 1.0, "role check") for l in P.role_lanes]
        G.L("{ bool ok_ = true;")
        for x in refs:
            G.L(f"  ok_ = ok_ && ({x} == ({T})0);")
        G.L("  if (!ok_) atomicOr(fail, 1); }")
        hdm = P.heads[P.memown][1]
        mdk, mdv = int(hdm["K4"].out), int(hdm["V4"].out)
        fdim = hdm["h"].flag_dim
        for r, e in enumerate(kv_map(G, P.memown, "K4")):
            G.L(f"{{ const {T} v_ = {e}; IK[i * {mdk} + {r}] = v_;" + (f" if (v_ != ({T})1) atomicOr(fail, 1);" if r == fdim else "") + " }")
        for r, e in enumerate(kv_map(G, P.memown, "V4")):
            G.L(f"{{ const {T} v_ = {e}; IV[i * {mdv} + {r}] = v_; }}")
        rec_store(G, "RECI", "rr", later_writers(allns, ip["hi"]))
        P.rec_in = G.recorded if record else None
        ki = [f"__global__ void k14_in(const int16_t* __restrict__ TOK, const int64_t* __restrict__ POS, int64_t n, "
              f"const {T}* __restrict__ ETe, const int64_t* __restrict__ FDI, const {T}* __restrict__ QCI, "
              f"int32_t* __restrict__ fail, {T}* __restrict__ IK, {T}* __restrict__ IV, {T}* __restrict__ RECI) {{",
              "  const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;", "  if (i >= n) return;",
              "  const int t = (int)TOK[i]; const int64_t ri = POS[i];",
              f"  if (t < {int(CC.L_IS0)} || t >= {int(CC.L_IS0) + 256} || t >= {V} || ri < 0) {{ atomicOr(fail, 1); "
              f"for (int j_ = 0; j_ < {mdk}; j_++) IK[i * {mdk} + j_] = ({T})0; for (int j_ = 0; j_ < {mdv}; j_++) "
              f"IV[i * {mdv} + j_] = ({T})0; return; }}"] + G.lines + ["}", ""]
        out += [""] + helpers + ki + [
            "void inrows(torch::Tensor TOK, torch::Tensor POS, int64_t n, torch::Tensor ETe, torch::Tensor FDI, torch::Tensor QCI, "
            "torch::Tensor fail, torch::Tensor IK, torch::Tensor IV, c10::optional<torch::Tensor> RECI) {",
            "  const c10::cuda::CUDAGuard guard(TOK.device()); if (n == 0) return;",
            f"  {T}* rc = RECI.has_value() && RECI->numel() ? RECI->data_ptr<{T}>() : nullptr;",
            "  k14_in<<<(unsigned)((n + 31) / 32), 32, 0, at::cuda::getCurrentCUDAStream()>>>(TOK.data_ptr<int16_t>(), "
            f"POS.data_ptr<int64_t>(), n, ETe.data_ptr<{T}>(), FDI.data_ptr<int64_t>(), QCI.data_ptr<{T}>(), "
            f"fail.data_ptr<int32_t>(), IK.data_ptr<{T}>(), IV.data_ptr<{T}>(), rc);", "}", "",
            "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def(\"inrows\", &inrows); }"]
        P.mem_dk, P.mem_dv = mdk, mdv
        return "\n".join(out) + "\n"

    # ================================================================== kernel S (per chunk: reference scores)
    ks_ = [f"__global__ void k11_scores(const int64_t* __restrict__ FD, const {T}* __restrict__ QC, const int64_t* __restrict__ QO, "
           f"const int32_t* __restrict__ DK, int NH, {T}* __restrict__ SC, uint8_t* __restrict__ SCc, int32_t* __restrict__ fail) {{",
           "  const int h = blockIdx.x; if (h >= NH) return;",
           "  const int64_t* fd = FD + h * 4; const int64_t n = fd[3]; const int dk = DK[h];",
           f"  const {T}* K = (const {T}*)fd[1];",
           "  if (n < 1) { if (threadIdx.x == 0) { atomicOr(fail, 1); SC[h] = 0; SCc[h] = 0; } return; }",
           f"  const {T}* kr = K + (n - 1) * dk;",
           "  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {",
           "    bool d = false; for (int j = 0; j < dk; j++) d = d || (K[i * dk + j] != kr[j]);",
           "    if (d) atomicOr(fail, 1);",
           "  }",
           "  if (threadIdx.x == 0) {",
           f"    {T} s; bool c = exact_dot10<{T}>(kr, QC + QO[h], dk, s); SC[h] = s; SCc[h] = c ? 1 : 0;",
           "  }", "}", ""]

    # ================================================================== kernel W (per chunk: the static weights)
    kw = [f"__global__ void k11_wt(const {T}* __restrict__ SC, const uint8_t* __restrict__ SCc, {T}* __restrict__ WT, "
          f"int32_t* __restrict__ fail) {{", "  if (threadIdx.x != 0 || blockIdx.x != 0) return;"]
    for (hs, d0, d1), sl in sorted(wsites.items(), key=lambda kv: kv[1]):
        hd = P.heads[P.sheads[hs]][1]
        kw.append(f"  {{ {T} w_ = ({T})0; if (!cq11(SC[{hs}], SCc[{hs}] != 0, (int64_t){d0}, (int64_t)0, true, (int64_t){d0 - d1}, "
                  f"{lit(hd['rho'])}, (int64_t){int(hd['cache'].dcap or 0)}, {lit(U)}, &w_)) atomicOr(fail, 1); WT[{sl}] = w_; }}")
    kw += ["}", ""]
    P.nwt = max(len(wsites), 1)
    out += [f"__constant__ int c_camd_{'_'.join(map(str, cs))}[{len(cs)}] = {{{', '.join(map(str, cs))}}};" for cs in sorted(camsets)]
    if mem12:
        from .gen12 import ht_helper
        helpers = helpers + ht_helper(T)
    if "fcarry" in opt:
        # lsm10 with the winner's value row and weight returned as well (the same text, two more outputs)
        i0 = next(i for i, x in enumerate(helpers) if "__device__ __forceinline__ int lsm10(" in x)
        i1 = next(i for i in range(i0, len(helpers)) if helpers[i].startswith("    return 1;"))
        body = list(helpers[i0 - 1:i1 + 2])
        body[1] = body[1].replace("int lsm10(", "int lsm10x(")
        j_ = next(i for i, x in enumerate(body) if "T U, T* o, int32_t* fail, int32_t* coll) {" in x)
        body[j_] = body[j_].replace("int32_t* coll) {", "int32_t* coll, const T** vep, T* wp) {")
        j_ = next(i for i, x in enumerate(body) if "for (int j = 0; j < DV; j++) o[j] = w * ve[j];" in x)
        body.insert(j_ + 1, "    *vep = ve; *wp = w;")
        if "ftab" in opt:
            j_ = next(i for i, x in enumerate(body) if "int32_t* coll, const T** vep, T* wp) {" in x)
            body[j_] = body[j_].replace("T* wp) {", "T* wp, const int64_t* __restrict__ FTH, const int32_t* __restrict__ FTG, int64_t FTM) {")
            j_ = next(i for i, x in enumerate(body) if "gb = gfind10((const int64_t*)Bs[3], BG, h);" in x)
            body[j_] = body[j_].replace("gb = gfind10((const int64_t*)Bs[3], BG, h);",
                                        "gb = (FTM >= 0 && h != (int64_t)-1) ? ftfind14(FTH, FTG, FTM, h) : "
                                        "gfind10((const int64_t*)Bs[3], BG, h);")
            body = [
                "// (opt ftab) the index of hash h among the base part's group hashes through an open-addressing table",
                "// (FTH: hash or -1 = empty, FTG: its group index; built and verified on the host): gfind10's result",
                "__device__ __forceinline__ int64_t ftfind14(const int64_t* __restrict__ H, const int32_t* __restrict__ G, "
                "int64_t mask, int64_t h) {",
                "    int64_t i = h & mask;",
                "    for (int64_t c = 0; c <= mask; c++) { const int64_t v = H[i]; if (v == h) return (int64_t)G[i]; "
                "if (v == (int64_t)-1) return -1; i = (i + 1) & mask; }",
                "    return -1;", "}"] + body
        helpers = helpers + body
    out += [""] + helpers + ks_ + kw + kp + km + kb + kt
    out += [
        "void scores(torch::Tensor FD, torch::Tensor QC, torch::Tensor QO, torch::Tensor DK, torch::Tensor SC, torch::Tensor SCc, "
        "torch::Tensor fail) {",
        "  const c10::cuda::CUDAGuard guard(FD.device()); int NH = (int)DK.size(0);",
        f"  k11_scores<<<NH, 128, 0, at::cuda::getCurrentCUDAStream()>>>(FD.data_ptr<int64_t>(), QC.data_ptr<{T}>(), "
        "QO.data_ptr<int64_t>(), DK.data_ptr<int32_t>(), NH, SC.data_ptr<" + T + ">(), SCc.data_ptr<uint8_t>(), fail.data_ptr<int32_t>());",
        "}", "",
        "#define COMMON11 CTX.data_ptr<int16_t>(), TD.data_ptr<int16_t>(), (const uint32_t*)RC.data_ptr<int32_t>(), "
        "(const uint32_t*)PRC.data_ptr<int32_t>(), NREC, (int)RMODE, N, NT, c0, p0, ETe.data_ptr<" + T + ">(), FD.data_ptr<int64_t>(), SC.data_ptr<" + T +
        ">(), SCc.data_ptr<uint8_t>(), LS.data_ptr<int64_t>(), LR.data_ptr<int64_t>(), WB.data_ptr<" + T +
        ">(), WBW, WT.data_ptr<" + T + ">(), fail.data_ptr<int32_t>(), coll.data_ptr<int32_t>()"
        + (", FCV.data_ptr<int64_t>(), FCW.data_ptr<" + T + ">()" if "fcarry" in opt else "")
        + (", FTH.data_ptr<int64_t>(), FTG.data_ptr<int32_t>(), FTM" if "ftab" in opt else ""),
        f"#define OPT11(x) ((x).has_value() && (x)->numel() ? (x)->data_ptr<{T}>() : nullptr)",
        "void pre(torch::Tensor CTX, torch::Tensor TD, torch::Tensor RC, torch::Tensor PRC, int64_t NREC, int64_t RMODE, int64_t N, int64_t NT, int64_t c0, int64_t p0, torch::Tensor ETe, torch::Tensor FD, torch::Tensor SC, "
        "torch::Tensor SCc, torch::Tensor LS, torch::Tensor LR, torch::Tensor WB, int64_t WBW, torch::Tensor WT, torch::Tensor fail, torch::Tensor coll, " + ("torch::Tensor FCV, torch::Tensor FCW, " if "fcarry" in opt else "") + ("torch::Tensor FTH, torch::Tensor FTG, int64_t FTM, " if "ftab" in opt else "") + ""
        "torch::Tensor CLS, torch::Tensor OVP, torch::Tensor OVK, torch::Tensor OVV, torch::Tensor OVF, c10::optional<torch::Tensor> RECP) {",
        "  const c10::cuda::CUDAGuard guard(CTX.device()); if (NT == 0) return;",
        "  k11_pre<<<(unsigned)((NT + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(COMMON11, CLS.data_ptr<uint8_t>(), "
        f"OVP.data_ptr<int64_t>(), OVK.data_ptr<{T}>(), OVV.data_ptr<{T}>(), OVF.data_ptr<uint8_t>(), OPT11(RECP));", "}", "",
        "void main_(torch::Tensor CTX, torch::Tensor TD, torch::Tensor RC, torch::Tensor PRC, int64_t NREC, int64_t RMODE, int64_t N, int64_t NT, int64_t c0, int64_t p0, torch::Tensor ETe, torch::Tensor FD, torch::Tensor SC, "
        "torch::Tensor SCc, torch::Tensor LS, torch::Tensor LR, torch::Tensor WB, int64_t WBW, torch::Tensor WT, torch::Tensor fail, torch::Tensor coll, " + ("torch::Tensor FCV, torch::Tensor FCW, " if "fcarry" in opt else "") + ("torch::Tensor FTH, torch::Tensor FTG, int64_t FTM, " if "ftab" in opt else "") + ""
        "torch::Tensor CLS, torch::Tensor ORD, torch::Tensor CY, torch::Tensor HV, c10::optional<torch::Tensor> PRED, torch::Tensor MM, "
        "int64_t EXPv, c10::optional<torch::Tensor> RECM, int64_t which) {",
        "  const c10::cuda::CUDAGuard guard(CTX.device()); if (NT == 0) return;",
        "  int16_t* pr = PRED.has_value() && PRED->numel() ? PRED->data_ptr<int16_t>() : nullptr;",
        f"  {T}* cy = CY.numel() ? CY.data_ptr<{T}>() : nullptr;",
        "  unsigned long long* mm = (unsigned long long*)MM.data_ptr<int64_t>();",
        "  if (which == 0) k11_main<<<(unsigned)((NT + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(COMMON11, "
        f"CLS.data_ptr<uint8_t>(), ORD.data_ptr<int64_t>(), cy, HV.data_ptr<{T}>(), pr, mm, (int)EXPv, OPT11(RECM));"] + ([f"  else if (which == 2) k11_bytes<<<dim3((unsigned)((NT + 127) / 128), {msplit}), 128, 0, "
            "at::cuda::getCurrentCUDAStream()>>>(COMMON11, "
            f"CLS.data_ptr<uint8_t>(), ORD.data_ptr<int64_t>(), cy, HV.data_ptr<{T}>(), pr, mm, (int)EXPv, OPT11(RECM));"]
           if msplit else []) + [
        "  else k11_tail<<<(unsigned)((NT + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(COMMON11, "
        f"CLS.data_ptr<uint8_t>(), ORD.data_ptr<int64_t>(), cy, HV.data_ptr<{T}>(), pr, mm, (int)EXPv, OPT11(RECM));", "}", "",
        "void wt(torch::Tensor SC, torch::Tensor SCc, torch::Tensor WT, torch::Tensor fail) {",
        "  const c10::cuda::CUDAGuard guard(SC.device());",
        f"  k11_wt<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(SC.data_ptr<{T}>(), SCc.data_ptr<uint8_t>(), WT.data_ptr<{T}>(), "
        "fail.data_ptr<int32_t>());", "}", "",
        "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def(\"scores\", &scores); m.def(\"pre\", &pre); m.def(\"main_\", &main_); "
        "m.def(\"wt\", &wt); }"]
    P.stats = dict(lines=len(out), carry=P.ncarry, heads=NH, mem_dk=mem_dk, mem_dv=mem_dv, em_dv=em_dv)
    P.mem_dk, P.mem_dv, P.em_dv = mem_dk, mem_dv, em_dv
    return "\n".join(out) + "\n"


def build(P, record=False, ctl=None, mem12=False, msplit=0, opt=()):
    from . import gpu_frames2 as G2
    src = (generate(P, record=record, ctl=ctl, mem12=mem12, msplit=msplit, opt=opt) if (mem12 or msplit or opt)
           else generate(P, record=record, ctl=ctl))
    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    d = os.path.join(os.path.expanduser(os.environ.get("RV_EXT_DIR", "~/.cache/torch_extensions/rv_ca")), "gen11_src")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"gen11_{h}.cu")
    if not os.path.exists(path):
        tmp = path + f".{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            fh.write(src)
        os.replace(tmp, path)
    return G2.load_ext("rv_gen11", path), src
