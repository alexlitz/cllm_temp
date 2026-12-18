#!/usr/bin/env python3
"""Self-host levels L1-L4 on the min-param runtime packages (llmvm-fp64 / llmvm-fp32,
state-vector form), every step verified by the windowed sound speculative verifier
(chain_verify.py).  Definitions: docs/SELFHOST_LEVELS.md.

  compile   the machine runs a compiler (bytecode + data, loaded by the package loader)
            with C source on stdin; its printf listing is parsed from the ACCEPTED stdout.
  l1        C0 = the shipped system prompt (system_prompt.json, built by the host
            compiler once) compiles a user program; == host; the program then runs.
  l2        C0 compiles the compiler's own source -> C1; C1 == host compiler32's bytecode
            and data for that source.  C1 is written to results/.
  l3        C1 (the MACHINE's output, read from l2's result file) compiles the programs
            (l3a) and/or its own source again -> C2 (l3b); C2 == C1 == host.
  The compiled programs run on the machine under the same verifier; exit codes checked.

Comparison with the host compiler is the GATE only; nothing the host compiler produces
is fed to the machine except the seed C0.

    python3 analysis/selfhost_levels/levels.py l2 --machine fp64 --B 128 --K 512
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_verify as CV  # noqa: E402

RESULTS = os.path.join(HERE, "results")
MASK = 0xFFFFFFFF
SRCS = {   # analysis/status_map/selfhost_pkg.py (the L1 battery)
    "oneliner": ("int main(){ return 6*7; }", 42),
    "ifelse": ("int main(){ int a; a = 5; if (a > 3) { a = a * 2; } else { a = a - 1; } return a; }", 10),
    "loop": ("int main(){ int i; int s; s = 0; i = 0; while (i < 10) { s = s + i; i = i + 1; } return s; }", 45),
}


def pkg(machine):
    import run_tier2 as RT
    api = RT.pkg(machine)
    mod = "c4vm_minflop" if machine == "fp64" else "c4vm_minflop_fp32"
    C = importlib.import_module(mod + ".compiler32")
    return api, C


def sha(words, data):
    h = hashlib.sha256()
    h.update(json.dumps([[int(w) & MASK for w in words], [int(b) & 0xFF for b in data]]).encode())
    return h.hexdigest()


def parse_listing(so):
    nums = [int(t) for t in so.split()]
    if not nums:
        return [], [], False
    nc = nums[0]
    words = nums[1:1 + nc]
    if len(nums) < 2 + nc:
        return words, [], False
    nd = nums[1 + nc]
    data = nums[2 + nc:2 + nc + nd]
    return words, data, len(nums) == 2 + nc + nd and len(data) == nd


def run_machine(a, words, data, stdin, argv, label):
    """Load (words, data) with the package loader and run under the chain verifier."""
    api, _ = pkg(a.machine)
    code_i, mem = api._load_words([int(w) for w in words], [int(b) for b in data], argv)
    code = [(int(i.op), int(i.imm)) for i in code_i]
    cv = CV.ChainVerifier(a.machine, code_i, code, a.B, a.K, a.device, a.mode,
                          log=lambda s: print(f"[{label}] {s}", flush=True))
    res, so = cv.run(mem, api.STACK_TOP, stdin, max_steps=a.max_steps,
                     progress_every=a.progress)
    return res, so


def compile_on_machine(a, cw, cd, src, label):
    api, C = pkg(a.machine)
    full = api.link_stdlib(src)                 # host text-level stdlib append (stated assist)
    stdin = full.encode() + (b"\0" if a.nul else b"")
    res, so = run_machine(a, cw, cd, stdin, ["cc"], label)
    words, data, well = parse_listing(so)
    hw, hd = C.compile_c(full, link_stdlib=False)
    hw = [int(w) & MASK for w in hw]
    hd = [int(b) & 0xFF for b in (hd or [])]
    mw = [int(w) & MASK for w in words]
    md = [int(b) & 0xFF for b in data]
    rec = dict(label=label, machine=a.machine, src_bytes=len(stdin), run=res,
               halted_verified=bool(res["stopped"] and res["stopped"]["why"] == "halted_verified"),
               compiler_exit=res["final_regs"][1] & MASK, listing_well_formed=well,
               words=len(mw), data=len(md), host_words=len(hw), host_data=len(hd),
               code_equal_host=mw == hw, data_equal_host=md == hd,
               sha_machine=sha(mw, md), sha_host=sha(hw, hd))
    if mw != hw:
        rec["first_code_diff"] = next((i for i, (x, y) in enumerate(zip(mw, hw)) if x != y),
                                      min(len(mw), len(hw)))
    if md != hd:
        rec["first_data_diff"] = next((i for i, (x, y) in enumerate(zip(md, hd)) if x != y),
                                      min(len(md), len(hd)))
    return rec, mw, md


def run_compiled(a, words, data, want, label):
    res, so = run_machine(a, words, data, b"", None, label)
    hv = bool(res["stopped"] and res["stopped"]["why"] == "halted_verified")
    ex = res["final_regs"][1] & MASK
    return dict(label=label, run=res, halted_verified=hv, exit=ex, want=want,
                exit_ok=hv and ex == want, stdout=so.decode("latin-1"))


def load_seed(a):
    api, _ = pkg(a.machine)
    sp = json.load(open(api._SP_PATH))
    return sp["code"], sp["data"], api._SP_PATH


def compiler_source(a):
    api, _ = pkg(a.machine)
    return open(api._SP_PATH.replace("system_prompt.json", "system_prompt.c")).read()


def save(a, name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    p = os.path.join(RESULTS, f"{a.machine}_{name}_{a.tag}.json")
    fl = sys.modules.get("c4vm_minflop_fp32.fp32_limb")
    obj = dict(obj, runtime=os.environ.get("LLMVM_RUNTIME", a.machine),       # llmvm-mixed: "mixed"
               lane_vm_class=getattr(getattr(fl, "Fp32LimbFullISAVM", None), "__name__", None))
    json.dump(obj, open(p, "w"), indent=1)
    print("wrote", p, flush=True)
    return p


def programs(a, cw, cd, who):
    out = []
    for name in a.only or list(SRCS):
        src, want = SRCS[name]
        rec, w, d = compile_on_machine(a, cw, cd, src, f"{who}:{name}")
        rec["program"] = name
        rec["compiled_run"] = run_compiled(a, w, d, want, f"{who}:{name}:run")
        rec["pass"] = bool(rec["halted_verified"] and rec["code_equal_host"]
                           and rec["data_equal_host"] and rec["compiled_run"]["exit_ok"])
        print(json.dumps({k: v for k, v in rec.items() if k not in ("run",)}, default=str)[:900],
              flush=True)
        out.append(rec)
    return out


def cmd_l1(a):
    cw, cd, path = load_seed(a)
    out = programs(a, cw, cd, "C0")
    save(a, "l1", dict(level="L1", compiler="C0 system_prompt.json", compiler_sha=sha(cw, cd),
                       programs=out, args=vars(a)))
    ok = all(r["pass"] for r in out)
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} L1 {a.machine} runtime "
          f"(LLMVM_RUNTIME={os.environ.get('LLMVM_RUNTIME', a.machine)}): C0 compiles "
          + "; ".join(f"{r['program']} {r['run']['accepted']} steps code==host {r['code_equal_host']} "
                      f"data==host {r['data_equal_host']} exit {r['compiled_run']['exit']}"
                      for r in out))
    return 0 if ok else 1


def cmd_l2(a):
    cw, cd, path = load_seed(a)
    src = compiler_source(a)
    t0 = time.time()
    rec, w, d = compile_on_machine(a, cw, cd, src, "C0:self")
    rec["seed_sha"] = sha(cw, cd)
    rec["seed_equal_host"] = rec["sha_host"] == rec["seed_sha"]
    rec["c1_equal_seed"] = (w == [int(x) & MASK for x in cw]) and (d == [int(x) & 0xFF for x in cd])
    rec["wall_total_s"] = time.time() - t0
    save(a, "l2", dict(level="L2", record=rec, c1=dict(code=w, data=d), args=vars(a)))
    ok = bool(rec["halted_verified"] and rec["code_equal_host"] and rec["data_equal_host"])
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} L2 {a.machine} runtime: the machine "
          f"compiled system_prompt.c in {rec['run']['accepted']:,} verified steps "
          f"({rec['run']['io_steps_accepted']:,} I/O); C1 {rec['words']} words / {rec['data']} data "
          f"== host compiler32 (code {rec['code_equal_host']}, data {rec['data_equal_host']}); "
          f"C1 == seed C0 {rec['c1_equal_seed']}; sha {rec['sha_machine'][:12]}; "
          f"{rec['run']['accepted_per_s']:,.0f} steps/s")
    return 0 if ok else 1


def cmd_l3(a):
    l2 = json.load(open(a.c1))
    cw, cd = l2[a.key]["code"], l2[a.key]["data"]
    out = dict(level="L3", c1_file=a.c1, compiler_key=a.key, c1_sha=sha(cw, cd), args=vars(a))
    ok = True
    if not a.self_only:
        progs = programs(a, cw, cd, a.key.upper())
        out["l3a_programs"] = progs
        ok &= all(r["pass"] for r in progs)
    if a.self or a.self_only:
        src = compiler_source(a)
        rec, w, d = compile_on_machine(a, cw, cd, src, a.key.upper() + ":self")
        rec["c2_equal_c1"] = (w == [int(x) & MASK for x in cw]) and (d == [int(x) & 0xFF for x in cd])
        out["l3b_self"] = rec
        out["c2"] = dict(code=w, data=d)
        ok &= bool(rec["halted_verified"] and rec["code_equal_host"] and rec["data_equal_host"]
                   and rec["c2_equal_c1"])
    save(a, "l3" + ("b" if a.self_only else ("ab" if a.self else "a")) + ("" if a.key == "c1" else "_" + a.key), out)
    parts = []
    for r in out.get("l3a_programs", []):
        parts.append(f"{a.key.upper()} compiles {r['program']} ({r['run']['accepted']} steps) == host "
                     f"{r['code_equal_host'] and r['data_equal_host']}, exit {r['compiled_run']['exit']}")
    if "l3b_self" in out:
        r = out["l3b_self"]
        parts.append(f"{a.key.upper()} compiles itself in {r['run']['accepted']:,} steps: C2 == C1 "
                     f"{r['c2_equal_c1']}, == host {r['code_equal_host'] and r['data_equal_host']}")
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} L3 {a.machine} runtime: " + "; ".join(parts))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["l1", "l2", "l3"])
    ap.add_argument("--machine", default="fp64", choices=["fp64", "fp32"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mode", default="eager", choices=["eager", "graph"])
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--K", type=int, default=512)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--nul", action="store_true",
                    help="append a NUL to stdin as the package's compile_on_machine does "
                         "(adds a phantom 4-byte global; data then differs from host)")
    ap.add_argument("--c1", help="l3: the l2 result JSON holding the machine-made compiler C1")
    ap.add_argument("--key", default="c1", help="l3: which compiler in the --c1 file (c1 | c2)")
    ap.add_argument("--self", action="store_true", help="l3: also compile the compiler (l3b)")
    ap.add_argument("--self-only", action="store_true")
    ap.add_argument("--max-steps", type=int, default=60_000_000)
    ap.add_argument("--progress", type=float, default=120.0)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    return {"l1": cmd_l1, "l2": cmd_l2, "l3": cmd_l3}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
