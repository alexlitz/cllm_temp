"""Small exact cells used by the framed machines (shared by fp64 and fp32).

Every helper appends Units/Heads to a Spec.  Exactness conditions are stated per
helper; the proofs in proofs/ check them on the built weights.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .core import Head, Lin, Spec, Unit

GATE = 64.0          # swiglu gate gain: silu(64*g) == 64*g exactly for integer g >= 1, == 0 at 0


class Cells:
    def __init__(self, spec: Spec):
        self.s = spec
        self._n = 0

    def _name(self, base: str) -> str:
        self._n += 1
        return f"{base}#{self._n}"

    # ------------------------------------------------------------------ FFN --
    def lin(self, out: str, w: Lin, b: float = 0.0, role="lin", step=False, scale=1.0):
        u = Unit("lin", self._name(role), w=list(w), b=b, out=[(out, scale)], step=step, role=role)
        self.s.add_unit(u, [out])
        return out

    def relu(self, w: Lin, b: float, out: Lin, role="relu", step=False):
        u = Unit("relu", self._name(role), w=list(w), b=b, out=list(out), step=step, role=role)
        self.s.add_unit(u, [l for l, _ in out])

    def rnd(self, w: Lin, b: float, out: Lin, role="round", step=False):
        """R(w.x + b) with R(z) = (z + C) - C: round-to-nearest, exact for |z| < 2^51
        (fp64) / 2^22 (fp32) when z is never a half-integer."""
        u = Unit("round", self._name(role), w=list(w), b=b, out=list(out), step=step, role=role)
        self.s.add_unit(u, [l for l, _ in out])

    def gate(self, g: Lin, gb: float, val: Lin, vb: float, out: Lin, role="gate", step=False):
        """silu(64*(g.x+gb)) * ((val.x+vb)/64): equals (val) when the gate is 1,
        exactly 0 when it is 0.  Any finite value, any sign."""
        u = Unit("swiglu", self._name(role), w=[(l, w / GATE) for l, w in val], b=vb / GATE,
                 gw=[(l, w * GATE) for l, w in g], gb=gb * GATE, out=list(out), step=step, role=role)
        self.s.add_unit(u, [l for l, _ in out])

    def prod(self, a: Lin, ab: float, val: Lin, vb: float, out: Lin, role="prod", step=False):
        """(a)*(val) for a a non-negative integer (0 or >= 1): silu(64a) = 64a exactly."""
        self.gate(a, ab, val, vb, out, role=role, step=step)

    def sink(self, keys: List[Tuple[Lin, float]], out: Lin, role="sink", step=False):
        u = Unit("sink", self._name(role), w=[], keys=keys, out=list(out), step=step, role=role)
        self.s.add_unit(u, [l for l, _ in out])

    # composite exact integer predicates ------------------------------------
    def is_eq(self, x: Lin, c: float, out: str, role="eqdet", step=False):
        """[x == c] for integer x: relu(x-c+1) - 2relu(x-c) + relu(x-c-1)."""
        self.relu(x, -c + 1, [(out, 1.0)], role=role + "a", step=step)
        self.relu(x, -c, [(out, -2.0)], role=role + "b", step=step)
        self.relu(x, -c - 1, [(out, 1.0)], role=role + "c", step=step)
        return out

    def ge(self, x: Lin, c: float, out: str, role="ge", step=False, scale=1.0):
        """[x >= c] for integer x: relu(x-c+1) - relu(x-c)."""
        self.relu(x, -c + 1, [(out, scale)], role=role + "a", step=step)
        self.relu(x, -c, [(out, -scale)], role=role + "b", step=step)
        return out

    def and2(self, a: str, b: str, out: str, role="and", step=False, neg_b=False):
        """a AND b (or a AND NOT b) for 0/1 lanes."""
        if neg_b:
            self.relu([(a, 1.0), (b, -1.0)], 0.0, [(out, 1.0)], role=role + "n", step=step)
        else:
            self.relu([(a, 1.0), (b, 1.0)], -1.0, [(out, 1.0)], role=role, step=step)
        return out

    def floordiv_pow2(self, x: Lin, k: int, out: Lin, role="floor", step=False, xb: float = 0.0):
        """floor(x / 2^k) for integer x (|x| < 2^50): R((x - (2^k-1)/2) / 2^k)."""
        d = float(2 ** k)
        self.rnd([(l, w / d) for l, w in x], (xb - (d - 1) / 2) / d, out, role=role, step=step)

    def wrap32(self, x: Lin, out: str, xb: float = 0.0, role="wrap32", step=False):
        """x mod 2^32 for integer x, |x| < 2^50 (fp64)."""
        self.lin(out, x, xb, role=role + "_id", step=step)
        self.floordiv_pow2(x, 32, [(out, -float(2 ** 32))], role=role + "_q", step=step, xb=xb)
        return out

    def bytes_of(self, x: Lin, outs: Sequence[str], xb: float = 0.0, role="bytes", step=False,
                 nbytes: int = 4):
        """little-endian bytes of (x mod 256^nbytes), x integer (|x| < 2^50)."""
        self.lin(outs[0], x, xb, role=role + "_id", step=step)
        for k in range(1, nbytes + 1):
            o = [(outs[k - 1], -256.0)]
            if k < nbytes:
                o.append((outs[k], 1.0))
            self.floordiv_pow2(x, 8 * k, o, role=role + "_q", step=step, xb=xb)
        return outs

    # ----------------------------------------------------------- attention --
    def recency_head(self, flag: str, v: Sequence[Lin], o: Sequence[Lin], T: float, rho: float,
                     role: str, step=False):
        """softmax1 over rows: logit = T*flag - T/2 - rho*dist.  Exact one-hot pick of
        the most recent flagged row when (a) T/2 - rho*dmax > underflow and (b) older
        flagged rows trail by > underflow/rho rows (see proofs)."""
        h = Head(self._name(role), q=[([], T), ([], -T / 2)], k=[([(flag, 1.0)], 0.0), ([], 1.0)],
                 v=[list(x) for x in v], o=[list(x) for x in o], rho=rho, step=step,
                 support="flag", flag_dim=0, role=role)
        self.s.add_head(h, [l for od in o for l, _ in od])

    def match_head(self, q_vals: Sequence[str], q_sq: Sequence[str], k_vals: Sequence[str],
                   k_sq: Sequence[str], k_flag: str, v: Sequence[Lin], o: Sequence[Lin],
                   T: float, rho: float, role: str, step=False, q_zero: Sequence[str] = (),
                   dcap: int = 0):
        """Exact-match content head over byte keys:
        logit = T*(-sum_j (q_j - a_j)^2 - sum q_zero) + T*flag - T/2 - rho*dist."""
        q, k = [], []
        for qv, ka, ks in zip(q_vals, k_vals, k_sq):
            q.append(([(qv, 2 * T)], 0.0)); k.append(([(ka, 1.0)], 0.0))
            q.append(([], -T)); k.append(([(ks, 1.0)], 0.0))
        cq = [(l, -T) for l in q_sq] + [(l, -T) for l in q_zero]
        q.append((cq, -T / 2)); k.append(([], 1.0))
        q.append(([], T)); k.append(([(k_flag, 1.0)], 0.0))
        n = len(q_vals)
        h = Head(self._name(role), q=q, k=k, v=[list(x) for x in v], o=[list(x) for x in o],
                 rho=rho, step=step, support="cam", flag_dim=2 * n + 1,
                 cam_dims=tuple(2 * j for j in range(n)), cam_qdims=tuple(2 * j for j in range(n)),
                 cam_qscale=1.0 / (2 * T), role=role, dcap=dcap)
        self.s.add_head(h, [l for od in o for l, _ in od])
