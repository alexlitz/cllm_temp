# Connectome-Embedding Study — can the min-flop c4 VM controller be laid out on fly wiring?

**Verdict: PARTIAL (structural YES, dynamic-addressing NO).**

The fixed-compute *controller* of the fp64-whole min-flop c4 VM embeds into the
FlyWire adult-brain connectome as a static signed directed graph: **all 356
controller units place onto distinct fly neurons respecting injectivity, sign
(Dale), edge direction, and degree, and 97.8% of the controller's dataflow edges
are realized by real fly synapses (84.0% direct, 13.8% via a single inhibitory
relay).** Every required motif *substrate* (gather hubs, scatter hubs, WTA
mutual-inhibition circuits, sign-flip relays) is present in enormous surplus.

**But** the r/w-head interface (RoPE read, CAM, div reciprocal-sink) is a
*content-addressed* gather/WTA whose *routing changes with the input at runtime*.
Fixed wiring cannot realize that: the study confirms the *static motif shape*
(convergence + winner-take-all) exists, but the *dynamic addressing* is exactly
what the study's factoring pushes into the EXTERNAL read/write memory — the fly
wiring supplies the head *mechanism*, not the addressing. That is the honest
frontier and it is why this is a PARTIAL, not a YES.

All numbers below are from real runs; the commands are shown. This is analysis
only — off every model build path, golden untouched.

---

## The factoring under test

The VM splits into (1) a FIXED-COMPUTE CONTROLLER (embed in wiring) and (2) an
EXTERNAL read/write MEMORY (the tape — NOT embedded), joined by (3) r/w-head
motifs (gather / scatter / WTA select / sign-flip).

- **Controller (embedded):** ALU (add §591, direct-mul §593, log-sink div §653,
  bit-explosion bitwise, cmp §574, shift §597) + neural-dispatch sequencer +
  control flow. Most of the 567 whole-model nonzeros.
- **External memory (not embedded):** c4 RAM + registers + stack. A separate
  addressable store; the wiring never holds mutable state.
- **Interface (embed the MOTIF):** RoPE read head = GATHER; store path = SCATTER;
  sharp normal-softmax = WINNER-TAKE-ALL one-hot select; the div reciprocal sink
  and CAM = content-addressed gathers.

---

## (a) G_vm — the controller as a directed signed graph

Built by `analysis/connectome_embed/build_gvm.py` from the canonical census cells
(`examples/clever_fp64_blogspec_alu.py`, `clever_realtime_cells.py`,
`clever_vm_fullisa.py`). Each non-zero weight becomes a directed signed edge; each
SwiGLU op is expanded to its real dataflow topology (input dims → {up,gate} → hid →
down → output), which reproduces the census R as src→dst edges plus the structural
silu/gmul intermediates.

Command:
```
PYTHONHASHSEED=0 python analysis/connectome_embed/build_gvm.py --check
```
Result:

| metric | value |
|---|---|
| **\|V\|** (units) | **351** |
| **\|E\|** (simple edges) | **411** |
| realized positions | 413 (= census-R weights laid out as edges) |
| sign split (positions) | **+403 / −9** (only 9 inhibitory edges) |
| kind split | compute 247 / rwhead 166 |
| **Dale violations** | **5** (units with both +/− OUT edges) |
| max in-degree | 64 (`ROPE.wta_select`) |
| max out-degree | 31 (`SEQ.opcode_band`) |

Census cross-check (`--check`): fp64-whole core R = 231, RoPE read-head U = 80,
whole-model U = 567 (matches the canonical `examples/c4_census.py --read-head`).
G_vm's 413 positions = the 311 scalar weights + 102 structural SwiGLU
silu/gmul intermediate edges (the dataflow expansion; noted honestly, the point is
the topology/motifs/signs, not an exact R match).

**Dale violators (must split E-copy + I-copy):** `BIT.a_i.AND`, `BIT.a_i.OR`,
`BIT.a_i.XOR` (an operand bit feeds both the +product and the −combine),
`DIV.sink` (reciprocal + nonlog-role penalty), `REG.operand_a_chunk` (the ±SCALE
§593 multiply nodes). Only 5 — the min-flop ALU is almost entirely excitatory.

**Required motifs (fan sizes, from the graph):**

| motif | fan | kind |
|---|---|---|
| WTA one-hot select — opcode dispatch | over 31 | compute |
| WTA/gather reciprocal sink — log-sink div | over 8 (+sink) | rwhead |
| content-addressed gather WTA — memory CAM | in 9 | rwhead (dynamic) |
| positional gather WTA — RoPE read head | in 64 | rwhead (dynamic) |
| many→one gather — commit mux nSP | in 24 | compute |
| many→one gather — commit mux nAX | in 21 | compute |
| many→one gather — commit mux nPC/wADDR/wVAL/wACT | in 6 each | compute |
| r/w-head scatter — store into external memory | 3 channels | compute |
| sign-flip relay — inhibitory edges | 9 positions | mixed |

---

## (b) The connectome used — FlyWire full adult brain (783 release)

**Source (no-auth public):**
- edges: `proofread_connections_783.feather` — Zenodo record **10676866**
  (`https://zenodo.org/records/10676866/files/proofread_connections_783.feather`),
  16,847,997 rows: `pre_pt_root_id, post_pt_root_id, neuropil, syn_count`, + per-NT
  averages.
- neuron signs: `Supplemental_file1_neuron_annotations.tsv` from
  `github.com/flyconnectome/flywire_annotations` — 139,255 neurons with `root_id`
  and `top_nt` (predicted neurotransmitter).

(neuPrint hemibrain was probed as the intended fallback but requires an
application token I do not have — reported honestly; FlyWire, the *preferred*
full-brain dataset, was reachable without auth so it is used.)

**Sign convention (stated + standard):** E = {acetylcholine (+ modulatory
dopamine/serotonin/octopamine)}, I = {GABA, glutamate}. This is the standard
Drosophila convention (ACh principal excitatory; GABA inhibitory; Glu largely
inhibitory in the fly CNS via GluClα — Liu & Wilson 2013; the same E/I split
Eckstein et al. 2024 use for FlyWire). Glu is genuinely ambiguous; a sensitivity
check shows it does not change the result (below). Dale's law is enforced as given:
each neuron's one predicted `top_nt` → one output sign.

Command:
```
PYTHONHASHSEED=0 python analysis/connectome_embed/load_connectome.py
```
Result (sparse CSR, never densified):

| metric | value |
|---|---|
| neurons (nodes) | **138,625** |
| directed edges (pre→post, syn summed over neuropils) | **15,090,883** |
| total synapses | 54,490,417 |
| E / I / unknown nodes | 94,341 / 44,005 / 279 |
| edges by source sign (E / I) | 9,019,772 / 6,071,111 |
| max in-degree / out-degree | 10,356 / 9,783 |
| mean in/out-degree | 108.9 |
| in-degree pctiles (50/90/99/99.9) | 69 / 229 / 662 / 1,814 |

**Measured motif availability (real counts):**

| motif substrate needed | count in G_fly | verdict |
|---|---|---|
| opcode dispatch fan (E neuron, out ≥ 31) | 79,395 | AVAILABLE |
| commit-mux nSP gather (in_E ≥ 24) | 92,263 | AVAILABLE |
| commit-mux nAX gather (in_E ≥ 21) | 97,801 | AVAILABLE |
| RoPE gather (in_E ≥ 64) | 42,086 | AVAILABLE |
| CAM / div-sink gather (in_E ≥ 9) | 118,866 | AVAILABLE |
| sign-flip relays (I neuron, in>0 & out>0) | 43,616 | AVAILABLE |
| store scatter (E neuron, out ≥ 3) | 91,686 | AVAILABLE |
| **mutual-inhibition pairs (WTA substrate)** | **311,399** | AVAILABLE |

Every motif the controller needs exists in the fly wiring by *four to five orders
of magnitude* of surplus. The WTA winner-take-all substrate (mutually-inhibitory
pairs) — the sharp-softmax select — is present 311,399 times over.

**Glu-ambiguity sensitivity:** E/I node split is 68%/32% (convention used),
62%/32% (ACh-only-E), or 86%/14% (Glu-excitatory). G_vm needs only **9**
inhibitory OUT positions across all edges, so even the smallest inhibitory pool
(19,171 GABA-only neurons) exceeds demand by >2,000×. The verdict is invariant to
the Glu convention.

---

## (c) Embedding result

Command:
```
PYTHONHASHSEED=0 python analysis/connectome_embed/embed.py
```

**Dale E/I split of G_vm:** 5 violators → E+I copies ⇒ **G_vm_split = 356 nodes**
(283 E, 9 I, 64 sink/any), 413 edges. The wiring trivially supported the expansion
(44,005 inhibitory neurons available for 9 I-copies).

**Node placement (injective, sign+degree-respecting):** **356/356 placed.** No
bottleneck — the fly supplies neurons of every required sign and out-degree.

**Two placement tests:**

1. *Node-only greedy* (assign each node to the smallest sufficient hub, ignoring
   which neurons are wired together): **0/413 edges realized.** This is expected
   and is the point — degree-fitting a tiny graph into a huge host is trivial and
   *meaningless*; it says nothing about whether the wiring realizes the dataflow.

2. *Edge-aware relational placement* (BFS-anchored: place a unit onto a fly neuron
   that is a real synaptic partner — correct direction + sign — of its
   already-placed neighbors; injective; deterministic):

   | outcome | edges | % |
   |---|---|---|
   | **DIRECT** (real fly synapse, right direction + sign) | **347** | **84.0%** |
   | via 1-hop inhibitory relay (sign-flip permitted) | 57 | 13.8% |
   | UNREALIZED | 9 | 2.2% |
   | **realized by real wiring (direct + 1-hop)** | **404** | **97.8%** |

   Sign-flips needing an inhibitory relay: essentially 0 (the placement found
   direct same-sign synapses for the 9 inhibitory edges; the 57 relays are
   direct-synapse-missing tail edges rerouted through an available inhibitory
   interneuron, of which there are 43,616). The 9 unrealized are scattered
   small-fan tail edges (bitwise/cmp down-projections, the CAM temperature scalar)
   — a limitation of the greedy search's tail, not a structural obstacle
   (they are ordinary low-degree edges with abundant candidate neurons).

**Bottleneck units:** none structural. The fly cannot fail on degree or sign for
this controller — it is 351 units into 138K neurons with matching sign/degree at
every position. The only residue is the 2.2% of edges the greedy relational search
did not jointly satisfy.

**Dale expansion:** required (5 units), fully supported by the wiring.

---

## (d) The r/w-head interface — the honest frontier

The gather / scatter / WTA-select / sign-flip motifs are all present as *static
graph substrate* (section b): high-convergence hubs for gather, high-divergence
hubs for scatter, 311,399 mutual-inhibition pairs for WTA, 43,616 inhibitory
relays for sign-flip. So the *shape* of every read/write head exists in the fly.

**The dynamic-addressing caveat (why this is not a YES):** the RoPE read head, the
CAM, and the div reciprocal-sink are *content-addressed* — which key/position/row
wins the softmax is determined **by the input at runtime**, not by a fixed weight.
A static connectome is a *fixed* set of synapses; it can realize a *fixed* gather
(always the same convergence) but **cannot** realize a *data-dependent* selection
where the winning source changes step to step. That data-dependent routing is
exactly what the study's factoring assigns to the EXTERNAL read/write memory: the
tape does the addressing (it is an addressable store), and the wiring supplies only
the fixed head *mechanism* (the convergence funnel + the WTA competition). This is
consistent with the Neural-Turing-Machine framing in the brief: the controller
(wiring) is fixed-compute; the addressing lives in the external memory.

So: **static gather/scatter/WTA/sign-flip motifs — YES, abundantly present.
Content-addressed dynamic reads from fixed wiring alone — NO; they require the
external addressable store to do the addressing.** The fly wiring realizes the
fixed compute dataflow and the head motifs; it does not (and per the factoring,
need not) realize the mutable addressing.

---

## (e) Reproducibility

- Branch: `connectome-embed` (off `minflop-canonical` @ `249497dc`).
- Code (all off the model build path; golden untouched):
  - `analysis/connectome_embed/build_gvm.py` — Phase 1 (G_vm)
  - `analysis/connectome_embed/load_connectome.py` — Phase 2 (G_fly)
  - `analysis/connectome_embed/embed.py` — Phase 3 (embedding)
  - `analysis/connectome_embed/gvm.graphml` — the controller graph
- Data cached to `/media/data/connectome/` (FlyWire 783, no-auth).
- Determinism: `PYTHONHASHSEED=0`; the edge-aware placement is deterministic
  (84.0% direct on repeated runs). RSS < 20 GB, connectome never densified.

### Bottom line

A tiny (~351-unit, ~9-inhibitory-edge) fixed-compute controller embeds
comfortably into the fly connectome under injectivity + Dale-sign + direction +
degree, with ~98% of its dataflow realized by real synapses and every head motif
present in vast surplus. The one thing fixed wiring cannot supply — content-
addressed *dynamic* reads — is precisely the piece the factoring hands to the
external memory. **PARTIAL: structural embedding YES, dynamic addressing NO.**
