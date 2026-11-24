"""ctypes wrapper of native_draft.c: a drop-in for tier2_core.machine_draft (same
DraftResult).  Untrusted: it only proposes; equality with machine_draft is checked by
``selftest`` (corpus + long programs) only so that acceptance stays high."""
import ctypes
import os
import subprocess

import numpy as np

import tier2_core as T

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "native_draft.c")
LIB = os.path.join("/tmp", f"native_draft_{os.getuid()}.so")
_lib = None
_code_cache = {}
P = ctypes.POINTER(ctypes.c_int64)


def lib():
    global _lib
    if _lib is None:
        if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
            subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-static-libgcc", "-o", LIB + ".tmp", SRC])
            os.replace(LIB + ".tmp", LIB)
        _lib = ctypes.CDLL(LIB)
        _lib.draft.restype = ctypes.c_int
    return _lib


def _p(a):
    return a.ctypes.data_as(P)


def machine_draft_native(code, mem0, K, pc0=0, sp0=0x400000, max_steps=20_000_000, base=0,
                         ax0=0, bp0=None):
    key = id(code)
    if key not in _code_cache:
        arr = np.asarray(code, dtype=np.int64).reshape(-1, 2)
        _code_cache.clear()
        _code_cache[key] = (code, np.ascontiguousarray(arr[:, 0]), np.ascontiguousarray(arr[:, 1]))
    _c, ops, imms = _code_cache[key]
    bp0 = sp0 if bp0 is None else bp0
    mem0 = mem0 or {}
    m0 = len(mem0)
    mk = np.fromiter((int(k) for k in mem0.keys()), dtype=np.int64, count=m0)
    mv = np.fromiter((int(v) for v in mem0.values()), dtype=np.int64, count=m0)
    max_steps = int(max_steps)
    ncp_cap = max_steps // K + 2
    cp_cap = max(1024, ncp_cap * (m0 + 64))
    mem_cap = m0 + min(max_steps, 1 << 22) + 16
    while True:
        regs = np.array([pc0, ax0, sp0, bp0], dtype=np.int64)
        mk2 = np.zeros(mem_cap, dtype=np.int64)
        mv2 = np.zeros(mem_cap, dtype=np.int64)
        mk2[:m0], mv2[:m0] = mk, mv
        mn = np.array([m0], dtype=np.int64)
        nst = min(max_steps, 1 << 26)
        states = np.empty((nst, 4), dtype=np.int64)
        cpr = np.empty((ncp_cap, 4), dtype=np.int64)
        off = np.zeros(ncp_cap + 1, dtype=np.int64)
        ck = np.empty(cp_cap, dtype=np.int64)
        cv = np.empty(cp_cap, dtype=np.int64)
        out = np.zeros(6, dtype=np.int64)
        rc = lib().draft(_p(ops), _p(imms), ctypes.c_int64(len(ops)), ctypes.c_int64(base),
                         _p(regs), _p(mk2), _p(mv2), _p(mn), ctypes.c_int64(mem_cap),
                         ctypes.c_int64(K), ctypes.c_int64(nst), _p(states), _p(cpr),
                         ctypes.c_int64(ncp_cap), _p(off), _p(ck), _p(cv), ctypes.c_int64(cp_cap),
                         _p(out))
        if rc == 0:
            break
        cp_cap = max(cp_cap * 2, int(out[4]) + 1024)
        mem_cap = max(mem_cap, int(out[5]) + 16)
    n, ncp = int(out[0]), int(out[1])
    r = T.DraftResult()
    r.states = states[:n] & T.MASK
    ckl, cvl = ck[:int(out[4])].tolist(), cv[:int(out[4])].tolist()
    cps = []
    for i in range(ncp):
        a, b = int(off[i]), int(off[i + 1])
        cps.append((int(cpr[i, 0]), int(cpr[i, 1]), int(cpr[i, 2]), int(cpr[i, 3]),
                    dict(zip(ckl[a:b], cvl[a:b]))))
    r.cps = cps
    r.halted, r.io, r.ax, r.nsteps = bool(out[2]), bool(out[3]), int(regs[1]) & T.MASK, n
    fm = int(mn[0])
    r.final_mem = dict(zip(mk2[:fm].tolist(), mv2[:fm].tolist()))
    return r


def same(a, b):
    return (np.array_equal(a.states, b.states) and a.halted == b.halted and a.io == b.io
            and a.ax == b.ax and a.nsteps == b.nsteps and a.final_mem == b.final_mem
            and len(a.cps) == len(b.cps)
            and all(tuple(x[:4]) == tuple(y[:4]) and x[4] == y[4] for x, y in zip(a.cps, b.cps)))


def native_chunk(ops, imms, base, regs, mk, mv, K, max_steps):
    """Array-in / array-out form for the pipeline's draft process (no Python dicts):
    returns dict(states (n,4) int64 masked, cpr (ncp,4) raw, off, ck, cv, halted, io,
    nsteps, fk, fv (memory after the last step))."""
    m0 = len(mk)
    ncp_cap = max_steps // K + 2
    cp_cap = max(1024, ncp_cap * (m0 + 64))
    mem_cap = m0 + max_steps + 16
    while True:
        r = np.array(regs, dtype=np.int64)
        mk2 = np.zeros(mem_cap, dtype=np.int64)
        mv2 = np.zeros(mem_cap, dtype=np.int64)
        mk2[:m0], mv2[:m0] = mk, mv
        mn = np.array([m0], dtype=np.int64)
        states = np.empty((max_steps, 4), dtype=np.int64)
        cpr = np.empty((ncp_cap, 4), dtype=np.int64)
        off = np.zeros(ncp_cap + 1, dtype=np.int64)
        ck = np.empty(cp_cap, dtype=np.int64)
        cv = np.empty(cp_cap, dtype=np.int64)
        out = np.zeros(6, dtype=np.int64)
        rc = lib().draft(_p(ops), _p(imms), ctypes.c_int64(len(ops)), ctypes.c_int64(base),
                         _p(r), _p(mk2), _p(mv2), _p(mn), ctypes.c_int64(mem_cap),
                         ctypes.c_int64(K), ctypes.c_int64(max_steps), _p(states), _p(cpr),
                         ctypes.c_int64(ncp_cap), _p(off), _p(ck), _p(cv), ctypes.c_int64(cp_cap),
                         _p(out))
        if rc == 0:
            break
        cp_cap = max(cp_cap * 2, int(out[4]) + 1024)
        mem_cap = max(mem_cap, int(out[5]) + 16)
    n, ncp, used, fm = int(out[0]), int(out[1]), int(out[4]), int(mn[0])
    return dict(states=states[:n] & T.MASK, cpr=cpr[:ncp].copy(), off=off[:ncp + 1].copy(),
                ck=ck[:used].copy(), cv=cv[:used].copy(), halted=bool(out[2]), io=bool(out[3]),
                nsteps=n, fk=mk2[:fm].copy(), fv=mv2[:fm].copy(), ax=int(r[1]) & T.MASK)


def arrays_to_raw(a):
    """Packer side: the array chunk -> the raw dict form Packer.pack expects."""
    ckl, cvl = a["ck"].tolist(), a["cv"].tolist()
    off = a["off"]
    cps = [(int(r[0]), int(r[1]), int(r[2]), int(r[3]),
            dict(zip(ckl[int(off[i]):int(off[i + 1])], cvl[int(off[i]):int(off[i + 1])])))
           for i, r in enumerate(a["cpr"])]
    return dict(c=a["c"], states=a["states"], cps=cps, halted=a["halted"], io=a["io"],
                nsteps=a["nsteps"], final_mem=dict(zip(a["fk"].tolist(), a["fv"].tolist())),
                last=a["last"], ax=a["ax"])
