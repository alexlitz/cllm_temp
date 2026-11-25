"""Initial-memory section (c4_min/selfhost_05b.init_section) is correct.

Part 1 (Z3, unbounded values): one group  IMM a; PSH; IMM v; SI  run under the 0.5B ISA
semantics (byte memory, little-endian, exactly c4_min/byte_memory_oracle_divmod.byte_ref_steps)
from ANY state (sp, ax, mem) with  a % 4 == 0  and the word [a, a+4) disjoint from the push
slot [sp-4, sp)  ends in  sp' = sp,  ax' = v,  mem' = mem[sp-4..sp) := a, then [a..a+4) := v.
By induction over the groups (each group's spec composes; words are distinct) the section
writes exactly the listed words and one scratch word below the entry SP.

Part 2 (EXH, per image): for each image used in the self-host gates (the compiler variant
with each test source, each compiled program, the Doom image) the generated section lists
every non-zero initial byte exactly once, word-aligned, in distinct words disjoint from the
scratch slot; and running the start stub + section on the reference gives memory equal to
the ABI initial memory on every byte, except the scratch word below STACK_TOP (overwritten by
the ABI prologue's first PSH) and the word at STACK_TOP (the seed BP saved by ENT 0, above
the ABI stack).  The ABI-equivalence of the whole run is checked separately
(check_abi_equivalence.py).

    python3 prove_init_section.py
"""
import json, sys
from pathlib import Path
import z3

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from c4_min import isa                                   # noqa: E402
from c4_min import selfhost_05b as SH                    # noqa: E402


def part1():
    BV = lambda n: z3.BitVecSort(n)                       # noqa: E731
    sp, ax, a, v = z3.BitVecs("sp ax a v", 32)
    mem = z3.Array("mem", BV(32), BV(8))

    def ww(m, addr, val):
        for j in range(4):
            m = z3.Store(m, addr + j, z3.Extract(8 * j + 7, 8 * j, val))
        return m

    def rw(m, addr):
        return z3.Concat(*[z3.Select(m, addr + j) for j in (3, 2, 1, 0)])

    # IMM a
    s_ax, s_sp, s_mem = a, sp, mem
    # PSH: sp -= 4; mem[sp] = ax
    s_sp = s_sp - 4
    s_mem = ww(s_mem, s_sp, s_ax)
    # IMM v
    s_ax = v
    # SI: addr = mem[sp]; sp += 4; mem[addr] = ax
    addr = rw(s_mem, s_sp)
    s_sp = s_sp + 4
    s_mem = ww(s_mem, addr, s_ax)
    spec_mem = ww(ww(mem, sp - 4, a), a, v)
    hyp = z3.And(z3.Extract(1, 0, a) == 0,
                 z3.Or(z3.ULE(a + 4, sp - 4), z3.UGE(a, sp)),       # word disjoint from push slot
                 z3.ULT(a, a + 4), z3.ULT(sp - 4, sp))              # no wrap
    k = z3.BitVec("k", 32)
    goal = z3.And(s_sp == sp, s_ax == v, z3.Select(s_mem, k) == z3.Select(spec_mem, k))
    sol = z3.Solver()
    sol.add(hyp, z3.Not(goal))
    r = sol.check()
    return r == z3.unsat, str(r)


def images():
    from c4_min.run_selfhost_05b import SRCS
    out = []
    for name, (src, _e) in SRCS.items():
        code, mem, info = SH.compiler_image(src)
        out.append((f"cc:{name}", code, mem, info, SH.STACK_TOP))
        words, data = SH.host_compile(src)
        code2, mem2, info2 = SH.image(words, data, argv=(b"a.out",))
        out.append((f"run:{name}", code2, mem2, info2, SH.STACK_TOP))
    from c4_min import doom_image_05b as DI
    import pickle
    d = pickle.load(open(DI.PKL, "rb"))
    dmem = {SH.DATA_BASE + i: b & 0xFF for i, b in enumerate(d["data"])}
    dcode, dinfo = DI.load()
    out.append(("doom", dcode, dmem, dinfo, DI.STACK))
    return out


def part2():
    rows = []
    ok = True
    for label, code, mem, info, top in images():
        n_pre = info["stub"] + info["init"]
        init = code[info["stub"]:n_pre]
        words = [init[4 * g].imm for g in range(len(init) // 4)]
        assert all(init[4 * g].op == isa.IMM and init[4 * g + 1].op == isa.PSH and
                   init[4 * g + 2].op == isa.IMM and init[4 * g + 3].op == isa.SI
                   for g in range(len(init) // 4)) and len(init) % 4 == 0
        distinct = len(set(words)) == len(words) and all(w % 4 == 0 for w in words)
        covers = {a & ~3 for a, v in mem.items() if v} == set(words)
        scratch_ok = all(w + 4 <= top - 4 or w >= top + 4 for w in words)
        tr = SH.ref_stream(code, n_pre)
        for _ in tr:
            pass
        got = SH.ref_stream.memory
        allowed = set(range(top - 4, top + 4))
        diff = sorted(b for b in set(got) | set(mem)
                      if got.get(b, 0) != mem.get(b, 0) and b not in allowed)
        good = distinct and covers and scratch_ok and not diff
        ok &= good
        rows.append(dict(image=label, words=len(words), distinct=distinct, covers=covers,
                         scratch_disjoint=scratch_ok, differing_bytes=len(diff), ok=good))
    return ok, rows


def main():
    p1, r1 = part1()
    p2, rows = part2()
    print(json.dumps(dict(z3_group_lemma=r1, images=rows), indent=1))
    if p1 and p2:
        print(f"PROOF_RESULT: PROVEN init-section group lemma (Z3 unsat, all 32-bit sp/ax/a/v and all "
              f"memories, under alignment + slot disjointness) and, for the {len(rows)} gate images, "
              f"the section lists every non-zero initial word once and its reference execution "
              f"leaves memory equal to the ABI initial memory on every byte outside [STACK_TOP-4, STACK_TOP+4)")
        return 0
    print(f"PROOF_RESULT: REFUTED z3={r1} images={[r for r in rows if not r['ok']][:2]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
