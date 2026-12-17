#!/usr/bin/env python3
"""Attribute the E1M1 per-PC step counts (doom_rt --profile) to functions, opcodes,
translation overhead and straight-line opcode n-grams.  *[draft -- AI-written, pending review]*
usage: analyze.py counts.bin [symbols.json] [out.json]"""
import sys, json, struct, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent
OPN_MX = {42:"JSRP",43:"LDL",44:"STL",45:"LDLP",62:"LEAP"}
OPN = {0:"LEA",1:"IMM",2:"JMP",3:"JSR",4:"BZ",5:"BNZ",6:"ENT",7:"ADJ",8:"LEV",9:"LI",10:"LC",11:"SI",12:"SC",13:"PSH",
       14:"OR",15:"XOR",16:"AND",17:"EQ",18:"NE",19:"LT",20:"GT",21:"LE",22:"GE",23:"SHL",24:"SHR",25:"ADD",26:"SUB",
       27:"MUL",28:"DIV",29:"MOD",30:"OPEN",31:"READ",32:"CLOS",33:"PRTF",38:"EXIT",39:"NOP",40:"LSEEK",41:"FSTAT",64:"GETC",65:"PUTC"}
_B = dict(OPN)
for _o in range(14, 30):
    OPN_MX[46 + _o - 14] = _B[_o] + "_I"; OPN_MX[66 + _o - 14] = _B[_o] + "_L"
OPN.update(OPN_MX)
POP = set(range(14, 30)) | {11, 12}

def load_img():
    b = (HERE.parent.parent / "browser_webgpu/web/doom_interactive_level32.c4img").read_bytes()
    n = struct.unpack_from("<I", b, 8)[0]
    code = []
    for i in range(n):
        o, v = struct.unpack_from("<bq", b, 32 + 9 * i)
        code.append(((o + 256) % 256, v))
    return code

def translate_map(code, bridge=True):
    """translated index -> (src index, role); mirrors program.rs translate_opts (e1m1)."""
    t = []
    for i, (op, imm) in enumerate(code):
        if op == 13: t += [(i, "PSH"), (i, "PSH.pad")]
        elif op == 3: t += [(i, "JSR.pad"), (i, "JSR.pad"), (i, "JSR"), (i, "JSR.landADJ")]
        elif bridge and op in (28, 29): t += [(i, "DIVMOD.psh"), (i, "DIVMOD.jsr"), (i, "DIVMOD.adj")]
        elif op in POP: t += [(i, OPN[op]), (i, "POP.adj")]
        else: t.append((i, OPN.get(op, str(op))))
    return t

def main():
    cb = Path(sys.argv[1]).read_bytes()
    counts = list(struct.unpack(f"<{len(cb)//8}Q", cb))
    meta = json.loads(Path(sys.argv[1] + ".json").read_text())
    nframes = meta["toFrame"] - meta["fromFrame"]
    sym = json.loads(Path(sys.argv[2] if len(sys.argv) > 2 else HERE / "e1m1_symbols.json").read_text())
    code = load_img()
    bridge = not meta["signedDivmod"]
    tmap = translate_map(code, bridge)
    N = len(counts)
    total = sum(counts)
    # translated program (ops) re-derived; helper region past len(tmap)
    funs = sym["functions"]
    starts = [a for a, _ in funs]
    import bisect
    def fun_of_src(i):
        k = bisect.bisect_right(starts, i) - 1
        return funs[k][1] if k >= 0 else "?"
    per_fun = collections.Counter(); per_role = collections.Counter(); per_op = collections.Counter()
    fun_role = collections.defaultdict(collections.Counter)
    for pc, c in enumerate(counts):
        if not c: continue
        if pc < len(tmap):
            src, role = tmap[pc]
            f = fun_of_src(src)
        else:
            f, role = "__sdiv/__smod bridge helper", "helper"
        per_fun[f] += c; per_role[role] += c
        fun_role[f][role] += c
    pf = lambda c: c / nframes
    res = {"windowSteps": total, "frames": nframes, "stepsPerFrame": total / nframes}
    res["functions"] = [{"fn": f, "stepsPerFrame": pf(c), "share": c / total} for f, c in per_fun.most_common(40)]
    res["roles"] = [{"role": r, "stepsPerFrame": pf(c), "share": c / total} for r, c in per_role.most_common()]
    res["fnRoles"] = {f: {r: pf(c) for r, c in fun_role[f].most_common(12)} for f, _ in per_fun.most_common(12)}
    Path(sys.argv[3] if len(sys.argv) > 3 else "/dev/stdout").write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
