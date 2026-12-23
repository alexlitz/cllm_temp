"""Build / export / payload helpers for the C4-C ONNX runtime (c4onnx.c).
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md.

  full_source()           softfloat.c + exp64.c + c4onnx.c (the c4 program; c4 has no #include)
  build_native()          gcc -m32 -O2 -fwrapv of full_source()  (int = pointer = 32 bits, as c4)
  export_model(kind, variant, path)
                          the canonical step graph (onnx_export.export(kv=True): per-head streaming
                          KV interface) re-encoded with standard sparse_initializers (same nodes)
  payload(...)            the runtime's input byte stream (format in c4onnx.c's header)
"""
from __future__ import annotations

import hashlib
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # c4_release
sys.path.insert(0, str(ROOT))
SF = ROOT / "c4_min/selfsim_l5b"
BUILD = Path(os.environ.get("C4ONNX_BUILD", "/tmp/c4onnx_build"))

F_FETCH24, F_IO, F_TOKENS, F_VISIBLE, F_PROGRESS, F_EXIT, F_SELECT, F_IEOF = 1, 2, 4, 8, 16, 32, 64, 128


def full_source(main_src: Path = HERE / "main_stdin.c") -> str:
    return ((SF / "softfloat.c").read_text() + "\n" + (SF / "exp64.c").read_text() + "\n"
            + (HERE / "c4onnx.c").read_text() + "\n" + Path(main_src).read_text())


def build_native(src_text: str | None = None, name: str = "c4onnx") -> Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    src_text = full_source() if src_text is None else src_text
    h = hashlib.sha256(src_text.encode()).hexdigest()[:12]
    c = BUILD / f"{name}_{h}.c"
    exe = BUILD / f"{name}_{h}"
    if not exe.exists():
        c.write_text(src_text)
        subprocess.run(["gcc", "-m32", "-O2", "-fwrapv", "-ffp-contract=off", "-static-libgcc", "-w",
                        "-o", str(exe), str(c)], check=True)
    return exe


def sparsify(model, density=0.5):
    """Move every rank-2 float initializer with fewer than density*size non-zeros to a standard
    sparse_initializer (values + linear int64 indices).  Nodes are unchanged."""
    import numpy as np
    from onnx import helper, numpy_helper
    g = model.graph
    keep, moved = [], 0
    for t in g.initializer:
        a = numpy_helper.to_array(t)
        if a.ndim == 2 and a.dtype.kind == "f" and a.size and np.count_nonzero(a) < density * a.size:
            flat = a.reshape(-1)
            idx = np.flatnonzero(flat).astype(np.int64)
            vals = numpy_helper.from_array(flat[idx].astype(a.dtype), t.name)
            ind = numpy_helper.from_array(idx, t.name + "_i")
            g.sparse_initializer.append(helper.make_sparse_tensor(vals, ind, list(a.shape)))
            moved += 1
        else:
            keep.append(t)
    del g.initializer[:]
    g.initializer.extend(keep)
    return moved


def export_model(kind: str, variant: str, path: Path, dense_path: Path | None = None):
    import onnx
    from c4_min.minparam_frames import onnx_export as OX
    if variant == "neural":          # the neural-stdout I/O build (</think> BYTE <think> output)
        from c4_min.minparam_frames import fp32, fp64, mixed
        if kind in ("mixed", "mixed-plan"):      # llmvm-mixed (docs/LLMVM_MIXED.md)
            spec = mixed.build(io="neural", signed_divmod=True, unbounded=True)
            net = mixed.compile_plan(spec) if kind == "mixed-plan" else spec.compile()
        else:
            assert kind in ("fp32", "fp64"), kind
            M = fp64 if kind == "fp64" else fp32
            spec = M.build(io="neural", signed_divmod=True, unbounded=True)
            net = spec.compile()
    else:
        from c4_min.minparam_frames.batch_u_check import get
        spec, net = get(kind, variant)
    tmp = Path(str(path) + ".dense.onnx") if dense_path is None else dense_path
    info = OX.export(net, tmp, kv=True)
    m = onnx.load(str(tmp))
    moved = sparsify(m)
    meta = head_meta(net)
    e = m.metadata_props.add()
    e.key = "c4onnx.head_select"
    e.value = " ".join(f"{f} {g}" for f, g in meta)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    if dense_path is None:
        tmp.unlink()
    info.update(sparse_moved=moved, sparse_bytes=os.path.getsize(path),
                fingerprint=spec.fingerprint()[:16], kind=kind, variant=variant)
    return spec, net, info


def head_meta(net):
    """Per head (graph order pk0, pk1, ...): (flag lane of the key, dominance gap g or 0).  g is
    evict.dominance_gap for non-cam heads with rho > 0 (the proven (D) rule); cam heads get 0."""
    from c4_min.minparam_frames.evict import dominance_gap
    out = []
    for kind, layer in net.layers:
        if kind != "attn":
            continue
        for hd in layer["heads"]:
            h = hd["h"]
            g = dominance_gap(h, net.spec.dtype) if (h.rho > 0 and h.support != "cam") else 0
            out.append((int(h.flag_dim), int(g)))
    return out


def payload(onnx_bytes: bytes, code, flags: int, max_tokens: int, data: bytes = b"",
            stdin: bytes = b"", meta=None, q5x=None) -> bytes:
    """q5x (0.5B driver only): dict(page=int, input=[local token ids], blocks=[[local token ids], ...]) written
    as the trailing "Q5X1" block (code paging page size, the prompt's input section, the stdin deliveries that
    answer the READ requests in order)."""
    out = [b"C4OB", struct.pack("<III", 1, flags, max_tokens), struct.pack("<I", len(onnx_bytes)),
           onnx_bytes, struct.pack("<I", len(code))]
    for ins in code:
        out.append(struct.pack("<II", int(ins.op) & 0xFFFFFFFF, int(ins.imm) & 0xFFFFFFFF))
    out += [struct.pack("<I", len(data)), bytes(data), struct.pack("<I", len(stdin)), bytes(stdin)]
    meta = meta or []
    out.append(struct.pack("<I", len(meta)))
    for f, g in meta:
        out.append(struct.pack("<ii", f, g))
    if q5x is not None:
        inp = [int(t) for t in q5x.get("input", [])]
        blocks = [[int(t) for t in b] for b in q5x.get("blocks", [])]
        out.append(b"Q5X1" + struct.pack("<II", int(q5x.get("page", 0)), len(inp)) + struct.pack(f"<{len(inp)}I", *inp))
        out.append(struct.pack("<I", len(blocks)))
        for b in blocks:
            out.append(struct.pack("<I", len(b)) + struct.pack(f"<{len(b)}I", *b))
    return b"".join(out)


def parse_tokens(stdout: str):
    toks, end = None, None
    for line in stdout.splitlines():
        if line.startswith("TOKENS"):
            try:
                toks = [int(x) for x in line.split()[1:]]
            except ValueError:          # the runtime died mid-line (its message follows)
                toks = None
        elif line.startswith("END"):
            end = dict(kv.split("=") for kv in line.split()[1:])
    return toks, end


def run_native(exe: Path, pl: bytes, timeout=None):
    r = subprocess.run([str(exe)], input=pl, capture_output=True, timeout=timeout)
    return r.returncode, r.stdout.decode("latin-1"), r.stderr.decode("latin-1")
