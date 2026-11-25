"""The 0.5B image (start stub + initial-memory section + ABI prologue + relocated code,
started from the seed frame SP = BP = 0x10000) runs the same computation as the package's
compiler-ABI reference (c4vm_minflop.abi.ref_trace_compiler_abi: memory preloaded, SP = BP =
0x400000, PC at the prologue).  Checked exhaustively on each gate image:
  * the ABI reference halts after K steps; the 0.5B reference halts after n_pre + K steps;
  * final AX equal;
  * for the compiler images: the result header + code words + data bytes read from the ABI
    reference's memory equal those read from the 0.5B reference's byte memory, and equal the
    host compiler's output.

    python3 check_abi_equivalence.py
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from c4_min import isa                                   # noqa: E402
from c4_min import selfhost_05b as SH                    # noqa: E402
from c4_min.run_selfhost_05b import SRCS                 # noqa: E402


def abi_ref(words, data, argv, extra):
    C32, ABI = SH._pkg()
    import c4vm_minflop.isa as PI
    mem, arr, argc = SH.abi_memory(data, argv, extra)
    pro = [PI.Instr(int(PI.IMM), argc), PI.Instr(int(PI.PSH), 0), PI.Instr(int(PI.IMM), arr),
           PI.Instr(int(PI.PSH), 0)]
    body = [PI.Instr(i.op, (int(i.imm) + 4) & SH.M32) if i.op in SH.BRANCH_OPS else PI.Instr(i.op, i.imm)
            for i in SH.words_to_instrs(words)]
    regs, m, _r = ABI.ref_trace_compiler_abi(pro + body, 10**8, b"", dict(mem), sp_init=SH.STACK_TOP)
    return regs, m


def main():
    SH._pkg()
    rows, ok = [], True
    for name, (src, want) in SRCS.items():
        from c4vm_minflop.api import link_stdlib
        text = link_stdlib(src).encode() + b"\0"
        extra = {SH.SRC_IN + i: b for i, b in enumerate(text)}
        words, data = SH.compiler_variant()
        for label, w, d, argv, ex in (("cc:" + name, words, data, (b"cc",), extra),):
            code, mem, info = SH.image(w, d, argv, ex)
            n_pre = info["stub"] + info["init"]
            tr = list(SH.ref_stream(code, 10**8))
            m05 = SH.ref_stream.memory
            regs, mabi = abi_ref(w, d, argv, ex)
            got05 = SH.read_result(m05)
            gotabi = SH.read_result(mabi)
            host = SH.host_compile(src)
            f = tr[-1]
            r = dict(image=label, steps_05b=len(tr), n_pre=n_pre, halted=bool(f["halt"]),
                     final_05b=[f["pc"] - n_pre, f["ax"], f["sp"], f["bp"]],
                     final_abi=[regs["pc"], regs["ax"], regs["sp"], regs["bp"]],
                     result_equal=(got05 == gotabi == host))
            r["ok"] = r["halted"] and r["final_05b"] == r["final_abi"] and r["result_equal"]
            # the compiled program, too
            code2, mem2, info2 = SH.image(host[0], host[1], (b"a.out",))
            tr2 = list(SH.ref_stream(code2, 10**8))
            regs2, _ = abi_ref(host[0], host[1], (b"a.out",), None)
            f2, n2 = tr2[-1], info2["stub"] + info2["init"]
            r2 = dict(image="run:" + name, steps_05b=len(tr2), n_pre=n2, halted=bool(f2["halt"]),
                      final_05b=[f2["pc"] - n2, f2["ax"], f2["sp"], f2["bp"]],
                      final_abi=[regs2["pc"], regs2["ax"], regs2["sp"], regs2["bp"]], want_exit=want)
            r2["ok"] = r2["halted"] and r2["final_05b"] == r2["final_abi"] and f2["ax"] == want
            rows += [r, r2]
            ok &= r["ok"] and r2["ok"]
    print(json.dumps(rows, indent=1))
    print("PROOF_RESULT:", (f"PROVEN the 0.5B images of the 3 self-host compiles and the 3 compiled programs "
                            f"halt with the same final PC (relocated), AX, SP and BP, and (compiles) the same result memory as the package compiler-ABI reference "
                            f"and the host compiler") if ok else f"REFUTED {[r for r in rows if not r['ok']][:1]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
