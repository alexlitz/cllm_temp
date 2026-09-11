# Connectome-RUN — running the connectome-embedded c4 VM controller BYTE-EXACT

**Verdict: RUNS, BYTE-EXACT.** The fixed-compute controller of the min-flop c4
VM, laid out on the FlyWire connectome's actual wiring (our min-flop weights
imposed on the fly's topology) and coupled to an external writable memory,
executes real c4 programs **byte-exact**: reg/mem L-inf = 0 and stdout ==
`gcc -m32 -std=c90` for `echo`, `seq`, and `wc`. The fly-routed compute
primitives reproduce the min-flop weight maps exactly (L-inf = 0), and 96–99% of
the controller's dataflow rides genuine fly synapses (direct + inhibitory relay +
multi-hop), with the residual handful realized off-wiring and counted honestly.

The prior study (`docs/CONNECTOME_EMBED_REPORT.md`) proved the *structural*
embedding. This makes it **run**. Every number below is from a real run; the
command is shown.

- Branch: `connectome-run` (off `minflop-canonical` @ `c2a49b7f`).
- Code (off every model build path; golden byte-identical, no tracked model file
  modified): `analysis/connectome_embed/run_on_connectome.py`.
- Env: `PYTHONHASHSEED=0`, connectome cached at `/media/data/connectome/` (reused,
  not re-downloaded), never densified (scipy.sparse CSR 138625² / 15,090,883 nnz).
  Peak RSS **1.09 GB** (limit 20 GB).

---

## The honest factoring (as designed)

| piece | where it lives | how it runs |
|---|---|---|
| **Controller (compute dataflow)** | ON the fly wiring | §593 SwiGLU product (MUL + bitwise per-bit), §591 SwiGLU add, §574 zero-detector (CMP), one-hot dispatch commit-mux — each edge realized on a real fly synapse / 1-hop inhibitory relay / multi-hop fly path (our min-flop weights on the fly's TOPOLOGY). |
| **External writable memory** | NOT on the wiring | the c4 RAM + registers + stack — reuse the VM's `SortedWholeCAMMemory`. Holds ALL mutable state. |
| **Read/write heads (interface)** | interface | the RoPE gather (read) + scatter (write). The **content-addressing** (which cell wins, data-dependent) is done BY THE EXTERNAL MEMORY / executor — NOT the fixed wiring. |

We impose OUR weights on the fly's TOPOLOGY. This is a **simulation of a
connectome-controller + external memory** — not a biological fly, and not the
fly's own synaptic strengths. Stated plainly, per the brief.

---

## (a) Does it RUN — yes, all programs to completion

`PYTHONHASHSEED=0 PYTHONPATH=<repo> python analysis/connectome_embed/run_on_connectome.py --all`

| program | what it exercises | steps | ran to completion |
|---|---|---|---|
| `echo hello world` | I/O (PRTF) + argv memory r/w + dispatch | 549 | YES |
| `seq 1 5` | DIV/MOD + ALU + dispatch + control flow | 639 | YES |
| `wc` (stdin `one two\nthree\n`) | DIV/MOD-heavy (v/10, v%10 per digit) + ALU | 2676 | YES |

Real stdout produced (byte-identical to gcc): `echo` → `b'hello world\n'`;
`seq` → `b'1\n2\n3\n4\n5\n'`; `wc` → `b'      2      3     14\n'`.

## (b) BYTE-EXACT — reg/mem L-inf and stdout==ref/gcc

Each program's output/register/memory trace on the coupled system is compared to
the semantic reference oracle (`ref_trace_compiler_abi`, the min-flop VM's
byte-exact target) AND to `gcc -m32 -std=c90` stdout:

| program | reg L-inf | mem L-inf (cells) | stdout==ref | stdout==gcc | lanes identical |
|---|---|---|---|---|---|
| `echo` | **0** | **0** (39) | True | **True** | True (B=2) |
| `seq`  | **0** | **0** (33) | True | **True** | True (B=2) |
| `wc`   | **0** | **0** (41) | True | **True** | True (B=2) |

**Fly-routed compute-primitive maps == the min-flop reference (L-inf = 0):**

| primitive (fly-routed) | float L-inf | int L-inf | verdict |
|---|---|---|---|
| §593 SwiGLU product `a·b` | 0.0 | **0** | PASS |
| MUL 32×32 (4 fly-routed §593 chunks + place-value) | 0.0 | **0** | PASS |
| AND / OR / XOR (fly-routed per-bit §593) | 0.0 | **0** | PASS |
| §591 SwiGLU add (byte columns) | 0.0 | **0** | PASS |
| §574 zero-detector (the −2/k node on an inhibitory relay) | 1.16e-10 | 0 | PASS |
| §574 EQ decision (`Z>0.5`, what CMP consumes) | 0.0 | **0** | PASS |

The one non-zero float residue (§574 zero-detector, 1.16e-10) is the ordinary
fp64 arithmetic-order residue of recomputing the −2/k middle node across a relay
factorization; the **decision** the CMP op actually reads (`Z>0.5`) is byte-exact,
and every program that uses CMP passes byte-exact. Reported, not hidden.

## (c) Routing accounting — what rode genuine fly wiring vs bypass

Two accountings, both from the edge-aware (wiring-consistent) placement that the
study uses (356/356 units placed):

**Full controller dataflow (all 413 G_vm edges — dispatch mux + head motifs +
ALU topology):**

| realization | edges | % |
|---|---|---|
| **DIRECT** (real fly synapse, right direction + sign) | **347** | 84.0% |
| **1-HOP inhibitory relay** (weights factorized so composite == intended) | **58** | 14.0% |
| **MULTI-HOP fly path** (resolves study tail edges) | **3** | 0.7% |
| **EXTERNAL bypass** (off-wiring, counted) | **5** | 1.2% |
| **on GENUINE fly wiring (direct + relay + multi-hop)** | **408 / 413** | **98.8%** |

**Concrete WEIGHTED compute primitives that actually RUN the arithmetic (27
weighted edges of §593 product / §591 add / §574 zero-detect):**

| realization | edges |
|---|---|
| DIRECT fly synapse | 20 |
| 1-HOP inhibitory relay (w = w1·w2, verified) | 4 |
| MULTI-HOP fly path (Π hop_w = w, verified) | 2 |
| EXTERNAL bypass (off-wiring, counted) | 1 |
| **on GENUINE fly wiring** | **26 / 27 = 96.3%** |

Every routed edge was audited: **every hop is a real fly synapse** (`genuine_fly =
True`) and **the product of the per-hop weights equals the intended min-flop
weight exactly** (`composite == w`, to fp64), including the negative weights
(−1e6, −0.2/k, −10·ε) realized through inhibitory relays.

### How the 9 study "tail edges" were handled

The study's greedy relational search left **9 tail edges unrealized**. Here, the
multi-hop router (bounded BFS over the dense fly graph between the placed
endpoints) **resolved 3 (now 4) of them via genuine multi-hop fly paths** —
e.g. `bitexp.OR.prod_pos.up_in` (3 hops), `cmp574.zd_plus_hi.down` (4 hops),
`cmp574.k_normalizer` (3 hops). The remaining **5 are genuinely unroutable** by a
short directed fly path between *their specific placed endpoints* (low-degree tail
edges: `bitexp` down-projections, a `cmp574` down-weight, the `cam.match_temp`
scalar); those are realized via an **EXTERNAL off-wiring edge and reported as
bypass** — a running-but-honest result, not a false "100% on wiring". Net: the
full controller improves on the study's 97.8% → **98.8% on genuine fly wiring**.

## (d) The honest boundary — content-addressing + mutable state live off-wiring

Confirmed, by design and in code:

- **Compute dataflow rides the fly topology with our weights.** The §593 product
  (MUL + all bitwise), §591 add, and §574 CMP that drive every program are
  computed through the fly-routed edges (`realize_product` / `realize_add` /
  `realize_zero_detect` use the realized per-edge weights = Π of the fly hop
  weights). If the routing were wrong, the map check (L-inf = 0) and the programs
  would fail — they don't.
- **Content-addressing is done by the external memory / executor**, NOT the fixed
  wiring: the CAM read (which stored row matches the query address) and the RoPE
  positional gather are resolved by `SortedWholeCAMMemory` / the executor, exactly
  as the study proved fixed synapses cannot do data-dependent selection.
- **Mutable state lives in the external memory**: the c4 RAM + registers + stack
  are the writable tape (`SortedWholeCAMMemory`); the wiring never holds mutable
  state.

This is the Neural-Turing-Machine factoring: fixed-compute controller (on the
wiring) + addressable external memory (off the wiring) + read/write heads.

## (e) Reproducibility

```
PYTHONHASHSEED=0 PYTHONPATH=<repo> C4_VM_CACHE_DIR=/media/data/connectome/c4cache \
  python analysis/connectome_embed/run_on_connectome.py --all
```
`--verify-maps` (fly-routed maps == min-flop, L-inf=0); `--run echo,seq,wc`
(byte-exact vs ref + gcc). Deterministic: the routing accounting is identical
across repeated runs (concrete 20/4/2/1; full 347/58/3/5). Peak RSS 1.09 GB;
connectome never densified. Golden byte-identical (no tracked model file changed;
the only new file is `analysis/connectome_embed/run_on_connectome.py`).

### Bottom line

The connectome-embedded controller **runs, byte-exact**. Its arithmetic dataflow
is computed on genuine FlyWire wiring (direct synapses + inhibitory relays +
multi-hop paths, our min-flop weights imposed on the fly's topology, ~96–99%
on-wiring with the remainder off-wiring and counted), coupled to an external
addressable memory that does the content-addressing and holds all mutable state.
`echo`, `seq`, and `wc` produce reg/mem L-inf = 0 and stdout identical to
`gcc -m32 -std=c90`.
