#!/usr/bin/env python3
"""Per-step state digest of the PYTHON draft of e1m1_verify.py / doom_verify.py (the
draft whose every step the Python fp64 lanes accepted in the 12-frame / boot->HALT runs)
over the first N translated steps: sha256 over u32le (PC, AX, SP, BP) after every step.
gates/trace_js_draft.mjs computes the same digest for the JS draft; equality means the JS
lanes (which accept every JS draft step) follow the same trajectory the Python package
lanes accepted."""
import hashlib, json, os, struct, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
D = os.path.join(REPO, "analysis", "speculation_all", "doom")
sys.path[:0] = [D, os.path.join(D, "vendor"), os.path.join(REPO, "c4_min", "doom_indefinite")]
mode, N = sys.argv[1], int(sys.argv[2])
MASK = 0xFFFFFFFF
if mode == "e1m1":
    import common as C
    import e1m1_verify as E
    from translate_signed import translate_doom_signed
    code, data, argc_at, hdr = C.load_c4img(C.IMG)
    tcode, _ = translate_doom_signed(code, argc_at)
    os.chdir(C.WAD_DIR)
    dr = E.make_draft(tcode, data, hdr["stack_top"])
else:
    import doom_draft as DD
    tcode, _src, data = DD.load_program()
    os.chdir(os.path.join(REPO, "analysis", "browser_webgpu", "web"))
    dr = DD.make_draft_class()(tcode, bytes(data))
h = hashlib.sha256()
t0 = time.time()
buf = bytearray()
for i in range(N):
    dr.step(None)
    buf += struct.pack("<IIII", dr.pc & MASK, dr.ax & MASK, dr.sp & MASK, dr.bp & MASK)
    if len(buf) >= 1 << 20:
        h.update(buf); buf = bytearray()
    if dr.halted:
        break
h.update(buf)
rep = dict(mode=mode, steps=i + 1, states_sha256=h.hexdigest(), wall_s=time.time() - t0,
           stdout_sha256=hashlib.sha256(bytes(dr.stdout)).hexdigest(), stdout_bytes=len(dr.stdout))
print(json.dumps(rep))
json.dump(rep, open(os.path.join(HERE, "..", "results", f"trace_python_draft_{mode}_{N}.json"), "w"), indent=1)
