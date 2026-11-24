#!/usr/bin/env python3
"""Census of every attention read in the built llmvm-qwen2.5-0.5b weights, and
a per-row dependency analysis that connects them to absmachine's read kinds.

Everything is extracted from the weights produced by the canonical builder
(c4_min/autonomous_qwen05b_divmod_endpark.py): head names are only labels.

Part 1 (census): for every (layer, q-head) whose o_proj block is non-zero:
   Q columns per RoPE pair, K columns per pair, OV (o_proj @ v_proj) source and
   destination bands; selector distances decoded from the cos/sin written on
   RoPE pairs 0..3; classification into
      FIXED    fixed-distance selector (positional key = the ONE lane)
      FETCH    content CAM over program entries       (K2)
      MEM      content CAM over store keys + sinks    (K3)
      UNIFORM  Q = 0, reads the BOS count             (K5)
   Anything else is a HOLE and fails the script.
Part 2 (dataflow): abstract interpretation over (row offset, residual dim):
   which tokens (frame delta, offset) / PROG / MEM / POS can each dim depend
   on, assuming (S1) a FIXED head reads exactly its selector distance,
   (S3) RMSNorm is a constant scale, (E1) the row-enable table below.
   Claims checked:
     D1 every emitted token depends only on tokens of its own frame and the
        35 tokens before it (frame delta 0 / -1), plus PROG, MEM, POS;
     D2 everything the MEM head reads from a key row (K and V columns) depends
        only on that row's own frame, the frame before it, PROG and POS, and
        never on MEM;
     D3 FETCH queries depend only on the previous frame's PC bytes 0..1.
Part 3 (key rules): the FFN units that create store keys / sinks are read
   back from the weights and compared with absmachine's key rules.
"""
from __future__ import annotations
import argparse, json, math, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import torch                                                      # noqa: E402
torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

HD, HALF = 64, 32
SEL_PAIRS = (0, 1, 2, 3)
PARK_PAIR = 21
CONTENT_PAIRS = tuple(range(24, 32))


def theta(j):
    return 1e6 ** (-j / 32.0)


def build():
    from c4_min import autonomous_qwen05b_divmod_endpark as A
    base = A._DIVMOD._BASE
    captured = {}
    orig = base._wire

    def wire(model, B, ffn):
        h = orig(model, B, ffn)
        captured.update(h)
        return h
    base._wire = wire
    try:
        vm = A.build(device=None)
    finally:
        base._wire = orig
    return A, base, vm, captured


def band_names(B, D):
    bands = [(k, v) for k, v in vars(B).items()
             if isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, int) for x in v)]
    names = []
    for d in range(D):
        cover = [(n, k) for k, (s, n) in bands if s <= d < s + n]
        if not cover:
            names.append(f"dim{d}")
            continue
        w = min(n for n, _ in cover)
        ks = [k for n, k in cover if n == w]
        s = next(v[0] for k, v in bands if k == ks[0])
        names.append("|".join(ks) + (f"[{d - s}]" if w > 1 else ""))
    return names


def short(names_list):
    """collapse 'BAND[i]' lists into 'BAND[i..j]' summaries"""
    out = {}
    for n in names_list:
        b, _, r = n.partition("[")
        out.setdefault(b, []).append(int(r[:-1]) if r else None)
    parts = []
    for b, idx in out.items():
        if idx == [None]:
            parts.append(b)
        else:
            idx = sorted(idx)
            parts.append(f"{b}[{idx[0]}..{idx[-1]}]" if len(idx) > 1 else f"{b}[{idx[0]}]")
    return ", ".join(parts)


def decode_distance(qcol_cos, qcol_sin):
    """qcol_cos[j] = g cos(th_j d), qcol_sin[j] = -g sin(th_j d) for j in SEL_PAIRS."""
    g = math.hypot(qcol_cos[0], qcol_sin[0])
    if g == 0:
        return None, 0.0
    best = None
    for d in range(0, 141):
        err = max(abs(qcol_cos[j] - g * math.cos(theta(j) * d)) +
                  abs(qcol_sin[j] + g * math.sin(theta(j) * d)) for j in SEL_PAIRS)
        if best is None or err < best[1]:
            best = (d, err)
    return (best[0], g) if best[1] < 1e-3 * g else ("UNDECODED", g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results" / "head_census.json")
    args = ap.parse_args()
    A, base, vm, labels = build()
    B, model = vm.B, vm.model
    D = model.config.hidden_size
    names = band_names(B, D)
    label_of = {v: k for k, v in labels.items()}
    label_of[(0, 4)] = "position_reciprocal (phase compensation)"
    MID = lambda nm: B.MID[0] + base.MID_NAMES.index(nm)
    msel_of = {B.MSEL[0] + o: o for o in range(35)}
    holes, heads_out = [], []
    report = dict(builder="c4_min/autonomous_qwen05b_divmod_endpark.py", hidden=D,
                  channels_used=B.D)

    # ---------------- row-enable table (E1) -----------------------------------
    byte_rows = [o for o in range(35) if o not in (0, 5, 10, 15, 20, 25, 34)]
    BYTEPOS_ROWS = [m + r for m in (0, 5, 10, 15, 20, 25) for r in (1, 2, 3)] + [30, 31, 32]
    def rows_of(dim):
        if dim == B.ONE[0]:
            return list(range(35))
        if dim in msel_of:
            return [msel_of[dim]]
        if dim == B.BYTEPOS[0]:
            return BYTEPOS_ROWS
        if B.ARITH_ROWS[0] <= dim < B.ARITH_ROWS[0] + 4:
            return [5 + dim - B.ARITH_ROWS[0]]
        if dim == B.G_INSTRE[0]:
            return []                      # program entry rows only: never a frame row
        return None

    # ---------------- part 1: census ------------------------------------------
    att = []      # per layer list of head records used by the dataflow
    for L, layer in enumerate(model.model.layers):
        sa = layer.self_attn
        q, k, v, o = (sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight, sa.o_proj.weight)
        for bias in (sa.q_proj.bias, sa.k_proj.bias, sa.v_proj.bias):
            assert bias is None or float(bias.abs().sum()) == 0.0
        recs = []
        for h in range(14):
            g = h // 7
            Q, K, V, O = q[h*HD:(h+1)*HD], k[g*HD:(g+1)*HD], v[g*HD:(g+1)*HD], o[:, h*HD:(h+1)*HD]
            if float(O.abs().sum()) == 0.0:
                if float(Q.abs().sum()) != 0.0:
                    heads_out.append(dict(layer=L, head=h, label=label_of.get((L, h), "?"),
                                          kind="NO-OUTPUT (Q wired, o_proj block zero: writes nothing)"))
                continue
            OV = (O.double() @ V.double())
            nz = torch.nonzero(OV.abs() > 0)
            ov_pairs = [(int(a), int(b)) for a, b in nz.tolist()]
            src = sorted({b for _, b in ov_pairs}); dst = sorted({a for a, _ in ov_pairs})
            qcols = sorted(set(torch.nonzero(Q.abs().sum(0)).flatten().tolist()))
            pairs_q = sorted({r % HALF for r in torch.nonzero(Q.abs().sum(1)).flatten().tolist()})
            rec = dict(layer=L, head=h, label=label_of.get((L, h), "?"), q_pairs=pairs_q,
                       ov_src=short([names[d] for d in src]), ov_dst=short([names[d] for d in dst]))
            kcols = lambda prs: sorted({c for p in prs for r in (p, p + HALF)
                                        for c in torch.nonzero(K[r]).flatten().tolist()})
            qcolsp = lambda prs: sorted({c for p in prs for r in (p, p + HALF)
                                         for c in torch.nonzero(Q[r]).flatten().tolist()})
            used_other = [p for p in pairs_q if p not in SEL_PAIRS and p not in CONTENT_PAIRS]
            rec["gate_pairs"] = {str(p): dict(q=short([names[c] for c in qcolsp([p])]),
                                              k=short([names[c] for c in kcols([p])]))
                                 for p in used_other}
            if PARK_PAIR in pairs_q:
                park_k = {names[c] for c in kcols([PARK_PAIR])}
                rec["park_keys"] = sorted(park_k)
                if not park_k <= {names[MID("BOS")], names[MID("END")]}:
                    holes.append(f"L{L}h{h}: park lane keys {park_k}")
            dflow = dict(L=L, h=h, ov=ov_pairs)
            sel_q = qcolsp(SEL_PAIRS)
            content_q = qcolsp(CONTENT_PAIRS)
            if not qcols:
                assert src == [MID("BOS")], (L, h, src)
                rec["kind"] = "UNIFORM"; dflow["kind"] = "UNIFORM"
            elif content_q and not sel_q:
                kc = kcols([p for p in pairs_q if p in CONTENT_PAIRS])
                qb = {names[c].split("[")[0] for c in content_q}
                kb = {names[c].split("[")[0] for c in kc}
                rec["content_q"], rec["content_k"] = sorted(qb), sorted(kb)
                dflow["qdims"] = content_q + qcolsp(used_other)
                if qb == {"PCB"} and kb == {"IDXB"}:
                    rec["kind"] = "FETCH"; dflow["kind"] = "FETCH"
                elif qb == {"MQB"} and kb == {"ADRB"}:
                    rec["kind"] = "MEM"; dflow["kind"] = "MEM"
                    dflow["kdims"] = sorted(set(kc) | set(kcols(used_other)))
                    dflow["vdims"] = src
                    rec["mem_k_cols"] = short([names[c] for c in dflow["kdims"]])
                else:
                    rec["kind"] = "HOLE"; holes.append(f"L{L}h{h}: content CAM {qb}->{kb}")
            elif sel_q and not content_q:
                # positional key must be the ONE lane only
                ksel = kcols(SEL_PAIRS)
                if ksel != [B.ONE[0]]:
                    holes.append(f"L{L}h{h}: selector key columns {[names[c] for c in ksel]}")
                targets = {}          # row offset -> distance
                table = []
                for c in sel_q:
                    d, gain = decode_distance([float(Q[j, c]) for j in SEL_PAIRS],
                                              [float(Q[j + HALF, c]) for j in SEL_PAIRS])
                    rows = rows_of(c)
                    table.append(dict(enable=names[c], distance=d, gain=round(gain, 3),
                                      rows=("prompt-only" if rows == [] else rows)))
                    if d == "UNDECODED" or rows is None:
                        holes.append(f"L{L}h{h}: selector on {names[c]} d={d} rows={rows}")
                        continue
                    for r in rows:
                        if r in targets and targets[r] != d:
                            holes.append(f"L{L}h{h}: two distances on row {r}")
                        targets[r] = d
                rec["selectors"] = table if len(table) <= 6 else (
                    f"{len(table)} row-gated selectors; distances {sorted({t['distance'] for t in table})}")
                rec["kind"] = "FIXED"; dflow["kind"] = "FIXED"; dflow["targets"] = targets
                if targets:
                    worst = max(d - r for r, d in targets.items())     # how far before own frame start
                    rec["max_distance"] = max(targets.values())
                    rec["cross_frame"] = any(d > r for r, d in targets.items())
                    rec["deepest_target"] = ("own frame" if worst <= 0 else
                                             f"previous-frame offset {35 - worst}" if worst <= 35 else "BEYOND")
                    if worst > 35:
                        holes.append(f"L{L}h{h}: target beyond the previous frame")
                else:
                    rec["cross_frame"] = False; rec["deepest_target"] = "prompt rows only"
            else:
                rec["kind"] = "HOLE"; holes.append(f"L{L}h{h}: mixed selector/content query")
            heads_out.append(rec); recs.append(dflow)
        att.append(recs)

    # ---------------- part 2: dataflow ----------------------------------------
    NF = 4                                   # frame deltas 0..-3 tracked exactly
    PROG, MEM, POS, FAR = (1 << (35 * NF + i) for i in range(4))
    FRAMEMASK = (1 << (35 * NF)) - 1

    def shift(mask):                         # one frame further back
        tok = mask & FRAMEMASK
        hi = tok >> (35 * (NF - 1))
        out = ((tok << 35) & FRAMEMASK) | (mask & ~FRAMEMASK)
        return out | (FAR if hi else 0)

    dep = [[0] * D for _ in range(35)]
    E = model.model.embed_tokens.weight
    byte_dims = sorted(set(torch.nonzero(E[A.T_BYTE(0):A.T_BYTE(0) + 256].std(0)).flatten().tolist()))
    assert {names[d].split("[")[0] for d in byte_dims} <= {"BITB|VBIT", "PHASE"}, \
        {names[d].split("[")[0] for d in byte_dims}
    for o in range(35):
        if o in byte_rows:
            for d in byte_dims:
                dep[o][d] = 1 << o
        elif o == 25:
            for nm in ("MST", "MNP"):
                dep[o][MID(nm)] = 1 << o
        elif o == 34:
            for nm in ("END", "SEED", "HALT"):
                dep[o][MID(nm)] = 1 << o
    first_write = {}                          # dim -> first layer that writes it

    for L, layer in enumerate(model.model.layers):
        new = [row[:] for row in dep]
        for hrec in att[L]:
            ov = hrec["ov"]
            for a, _ in ov:
                first_write.setdefault(a, L)
            if hrec["kind"] == "UNIFORM":
                for o in range(35):
                    for a, _ in ov:
                        new[o][a] |= POS
            elif hrec["kind"] in ("FETCH", "MEM"):
                tag = PROG if hrec["kind"] == "FETCH" else MEM
                for o in range(35):
                    m = tag
                    for c in hrec["qdims"]:
                        m |= dep[o][c]
                    for a, _ in ov:
                        new[o][a] |= m
            else:
                for o, d in hrec["targets"].items():
                    t = o - d
                    if t >= 0:
                        for a, b in ov:
                            new[o][a] |= dep[t][b]
                    else:
                        for a, b in ov:
                            new[o][a] |= shift(dep[t + 35][b])
        dep = new
        mlp = layer.mlp
        gate, up, down = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
        used = torch.nonzero(down.abs().sum(0)).flatten().tolist()
        ins, outs = {}, {}
        for u, c in torch.nonzero(gate[used]).tolist():
            ins.setdefault(u, set()).add(c)
        for u, c in torch.nonzero(up[used]).tolist():
            ins.setdefault(u, set()).add(c)
        for c, u in torch.nonzero(down[:, used]).tolist():
            outs.setdefault(u, []).append(c)
            first_write.setdefault(c, L)
        new = [row[:] for row in dep]
        for o in range(35):
            row, nrow = dep[o], new[o]
            for u, cols in ins.items():
                m = 0
                for c in cols:
                    m |= row[c]
                if m:
                    for c in outs.get(u, ()):
                        nrow[c] |= m
        if L == 21:
            dep_before_mem = [r[:] for r in dep]      # residual the L22 attention reads
        if L == 1:
            dep_before_fetch = [r[:] for r in dep]
        dep = new

    def describe(mask):
        out = []
        for f in range(NF):
            offs = [o for o in range(35) if mask >> (35 * f + o) & 1]
            if offs:
                out.append(f"frame{-f if f else '0'}:" + ",".join(map(str, offs)))
        out += [n for n, b in (("PROG", PROG), ("MEM", MEM), ("POS", POS), ("FAR", FAR)) if mask & b]
        return out
    ALLOWED = (1 << 70) - 1 | PROG | MEM | POS
    emit_dims = sorted(set(torch.nonzero(E[A.VBASE:A.VBASE + 308].abs().sum(0)).flatten().tolist()))
    d1 = {}
    for o in range(35):
        m = 0
        for c in emit_dims:
            m |= dep[o][c]
        d1[o] = m
    D1_ok = all(m & ~ALLOWED == 0 for m in d1.values())
    mem_heads = [r for recs in att for r in recs if r["kind"] == "MEM"]
    assert len(mem_heads) == 1 and mem_heads[0]["L"] == 22, [(r["L"], r["h"]) for r in mem_heads]
    mh = mem_heads[0]
    d2 = {}
    for o in range(35):
        m = 0
        for c in mh["kdims"] + mh["vdims"]:
            m |= dep_before_mem[o][c]
        d2[o] = m
    D2_ok = all(m & ~(ALLOWED & ~MEM) == 0 for m in d2.values())
    d3 = 0
    for recs in att:
        for r in recs:
            if r["kind"] == "FETCH":
                for o in range(35):
                    for c in r["qdims"]:
                        d3 |= dep_before_fetch[o][c]
    D3_ok = d3 & ~((1 << 35 + 1) | (1 << 35 + 2)) == 0
    # cross-frame FIXED reads must read embedding-pure source dims
    impure = []
    for L, recs in enumerate(att):
        for r in recs:
            if r["kind"] != "FIXED":
                continue
            if any(d > o for o, d in r["targets"].items()):
                bad = sorted({names[b] for _, b in r["ov"] if first_write.get(b, 99) < L})
                if bad:
                    impure.append(dict(layer=L, head=r["h"], dims=short(bad)))
    report["dataflow"] = dict(
        D1_emission_depends_only_on_own_and_previous_frame=D1_ok,
        D1_union=describe(__import__("functools").reduce(lambda a, b: a | b, d1.values())),
        D1_per_row={o: describe(m) for o, m in d1.items()},
        D2_mem_key_state_depends_only_on_own_and_previous_frame_no_MEM=D2_ok,
        D2_per_row={o: describe(m) for o, m in d2.items() if m},
        D3_fetch_query_is_previous_PC_bytes_0_1=D3_ok, D3_union=describe(d3),
        cross_frame_reads_of_non_embedding_dims=impure)
    if not (D1_ok and D2_ok and D3_ok):
        holes.append("dataflow claim failed")
    if impure:
        holes.append(f"cross-frame reads of derived dims: {impure}")

    # ---------------- part 3: key rules from the FFN weights ------------------
    def units_writing(L, dim):
        mlp = model.model.layers[L].mlp
        out = []
        for u in torch.nonzero(mlp.down_proj.weight[dim]).flatten().tolist():
            g = {int(c): float(mlp.gate_proj.weight[u, c]) for c in torch.nonzero(mlp.gate_proj.weight[u]).flatten().tolist()}
            out.append(g)
        return out
    from c4_min import isa
    OPB0 = B.OPB[0]
    def writers(dim):
        return {L: units_writing(L, dim) for L in range(24) if units_writing(L, dim)}
    w_meme = writers(B.G_MEME[0])
    assert list(w_meme) == [3], list(w_meme)
    key_rules = set()
    for g in w_meme[3]:
        ops = [c - OPB0 for c in g if OPB0 <= c < OPB0 + 40]
        offs = [msel_of[c] for c in g if c in msel_of]
        nmnp = getattr(B, "NMNP", (None,))[0]          # v2 (fix 1): MVAL-row keys gated off by NMNP
        if nmnp is not None and nmnp in g:
            assert 30 <= offs[0] <= 33 and g[nmnp] == -2.0 * g[OPB0 + ops[0]], g
            g = {c: v for c, v in g.items() if c != nmnp}
        assert len(ops) == 1 and len(offs) == 1 and set(g) <= {B.ONE[0], OPB0 + ops[0], B.MSEL[0] + offs[0]}, g
        assert g[B.ONE[0]] == -1.5 * g[OPB0 + ops[0]] == -1.5 * g[B.MSEL[0] + offs[0]], g   # AND of both
        key_rules.add((ops[0], offs[0]))
    want = set()
    for op in (isa.PSH, isa.SI, isa.SC, isa.JSR, isa.ENT):
        want |= {(op, o) for o in ((30,) if op == isa.SC else range(30, 34))}
    want |= {(isa.SI, o) for o in range(6, 10)} | {(isa.SC, 6)}
    keys_ok = key_rules == want
    w_lst = writers(B.LST[0])
    lst_ops = sorted(c - OPB0 for g in w_lst.get(2, []) for c in g if OPB0 <= c < OPB0 + 40)
    lst_ok = list(w_lst) == [2] and lst_ops == sorted((isa.PSH, isa.SI, isa.SC, isa.JSR, isa.ENT))
    w_mnpe = writers(B.G_MNPE[0])
    mn = w_mnpe.get(3, [{}])
    if getattr(B, "NMNP", None) is None:          # v1: L3 unit(msel33 - LST)
        sink_ok = (list(w_mnpe) == [3] and len(mn) == 1 and
                   set(mn[0]) == {B.ONE[0], B.MSEL[0] + 33, B.LST[0]} and
                   mn[0][B.MSEL[0] + 33] > 0 > mn[0][B.LST[0]])
    else:
        # v2: G_MNPE has no FFN writer; it is the MNP lane of L0 head mval8 (Delta 8 = row 33 of
        # a frame whose emitted MEM marker is MNP), one o_proj entry.  Plus END-row sinks: the
        # memcam key group's END column equals its BOS column (docs/REBUILD_05B_V2.md).
        o0 = model.model.layers[0].self_attn.o_proj.weight[B.G_MNPE[0]]
        nzo = torch.nonzero(o0).flatten().tolist()
        mm = getattr(vm, "mnp_sink_fix", {})
        es = getattr(vm, "end_sink", {})
        k22 = model.model.layers[es.get("layer", 22)].self_attn.k_proj.weight
        kv = es.get("kv_group", 1)
        bos = B.MID[0] + A.MID_NAMES.index("BOS"); end = B.MID[0] + A.MID_NAMES.index("END")
        sink_ok = (not w_mnpe and len(nzo) == 1 and float(o0[nzo[0]]) == 1.0 and bool(mm) and
                   bool(torch.equal(k22[kv * 64:(kv + 1) * 64, end], k22[kv * 64:(kv + 1) * 64, bos])))
    # key address/value sources: the head writing VALB (address) and the unit writing MBYTE
    adr_heads = [r for recs in att for r in recs if r["kind"] == "FIXED"
                 and any(B.VALB[0] <= a < B.VALB[0] + 32 for a, _ in r["ov"])]
    adr_ok = len(adr_heads) == 4
    for r in adr_heads:
        j = min(a for a, _ in r["ov"]) - B.VALB[0]
        j //= 8
        exp = {30 + kk: 30 + kk - (26 + j) for kk in range(4)}
        exp.update({6 + kk: 35 + 6 + kk - (21 + j) for kk in range(4)})
        adr_ok &= r["targets"] == exp and {names[b].split("[")[0] for _, b in r["ov"]} == {"BITB|VBIT"}
    w_mbyte = writers(B.MBYTE[0])
    mb_ok = list(w_mbyte) == [4] and all(set(g) <= {B.ONE[0], B.G_MEME[0], B.G_MNPE[0]} for g in w_mbyte[4])
    report["key_rules"] = dict(
        G_MEME_units_equal_absmachine_key_rows=keys_ok,
        G_MEME_rules=sorted((isa.NAMES[o], r) for o, r in key_rules),
        LST_ops_equal_STORE_OPS=lst_ok, sink_is_row33_and_not_LST=sink_ok,
        key_address_from_own_MADDR_rows30_33_and_prev_STK_rows6_9=adr_ok,
        key_value_is_own_input_byte=mb_ok)
    if not (keys_ok and lst_ok and sink_ok and adr_ok and mb_ok):
        holes.append("key-rule mismatch with absmachine")

    kinds = {}
    for r in heads_out:
        kinds[r["kind"].split(" ")[0]] = kinds.get(r["kind"].split(" ")[0], 0) + 1
    report.update(kinds=kinds, holes=holes, heads=heads_out,
                  selector=dict(G_SEL=base.G_SEL, G_GATE=base.G_GATE))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("kinds", "holes", "key_rules")}, indent=1))
    print(json.dumps({k: v for k, v in report["dataflow"].items() if "per_row" not in k}, indent=1))
    print("PASS" if not holes else "HOLES")
    if holes:
        print(f"PROOF_RESULT: REFUTED read classification has holes: {holes}"[:3000])
        return 1
    print(f"PROOF_RESULT: PROVEN every attention head of the built llmvm-qwen2.5-0.5b weights is one of "
          f"{sorted(kinds)} ({kinds}); 0 holes; dataflow D1/D2/D3 and the FFN key rules equal absmachine's "
          f"K1-K5 -- under assumptions S1 (FIXED heads attend exactly at the decoded distance), "
          f"S3 (RMSNorm = per-row scale), E1 (row-enable table)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
