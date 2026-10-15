# INTERP_SCRUBBING — causal scrubbing / interchange interventions on the fp64 whole-value min-flop cell runtime

Substrate: `examples/clever_fp64_whole_runtime.py` `Fp64WholeFullISAVM` (567 U) — §653
log-sink DIV/MOD, §593 direct half-product MUL, §591 whole-value ADD, §574 signed CMP,
shared-defaults + per-op-delta dispatch (one-hot commit), address-sorted latest-write-wins
CAM. Harness: `analysis/interp_scrub/scrub.py` (run `PYTHONHASHSEED=0 python
analysis/interp_scrub/scrub.py`). Intermediates in `/dev/shm`-free; RSS ~300 MB, CPU.

Method (Redwood-style): each documented mechanism is written as an interchange tree —
"activation X is interchangeable between two executions whenever condition C holds".
A scrub replaces X in run-1 with run-2's X and requires the scrubbed output to equal
run-1's true output **bitwise**. All outputs here are integer-valued fp64 (< 2^53), so
bitwise equality == exact integer equality; rejection strength is reported as integer
L-inf distance. WRONG hypotheses are scrubbed the same way and must DIVERGE.

Harness validity first: the instrumented replicas (the injection points) are verified
**bit-identical** to the deployed `divmod_logsink_batched` / `mul_direct_halves` over
4096 random 32-bit cases each, no-patch. VM-level scrubs (dispatch, CAM) call the REAL
deployed `_step_candidates` / `commit_onehot` / `SortedWholeCAMMemory` — only the
activation under test is interchanged.

## (a) Hypothesis trees (pseudocode)

```
DIV(a,b) :=
  recip = softmax1_logsink(b)              # node D1: interchangeable iff b1 == b2
  q0    = round(magic_floor(a * recip))    # node D2
  hi    = q0 * b                           # node D3: interchangeable iff (q0,b) equal
  corr  = (hi > a, hi + b <= a)            # node D4: interchangeable iff corr flags equal
  q     = q0 - corr[0] + corr[1]; r = a - q*b

MUL(a,b) :=
  al,ah,bl,bh = halves(a), halves(b)
  p_ll = al*bl ; p_lh = al*bh ; p_hl = ah*bl   # nodes M1..M3: p_xy interchangeable
                                                #   iff the (x,y) half-pair matches
  low  = p_ll + (p_lh + p_hl)*2^16 ; out = low & 0xFFFFFFFF

ADD(a,b)    := raw = a + b; out = raw & 0xFFFFFFFF      # node A1: raw interchangeable
                                                          # iff raw1 == raw2 (operand split free)
CMP(v,ax)   := vs,axs = s32(v), s32(ax); out = cmp(vs,axs)  # node C1: signed reinterpret
                                                              # determines the order
DISPATCH    := onehot = decode(op); next_k = commit(onehot, candidates_k)  # node P1:
                                                                             # committed state
                                                                             # interchangeable iff
                                                                             # opcode equal (state free)
CAM.read(A) := out = map[A] (latest write)  # node K1: stored-set interchangeable iff
                                             # latest value of A equal (history free)
```

## (b) Pass/fail table (n = valid pairs; PASS = bitwise on every pair; maxdiv = integer L-inf)

| Hypothesis | Kind | Result | n | margin / rejection strength |
|---|---|---|---|---|
| DIV D1: recip ⇄ equal-b | TRUE | PASS 256/256 | 256 | div 0; CI [0.985,1] |
| DIV D4: corr-flags ⇄ equal flags | TRUE | PASS 256/256 | 256 | div 0 |
| DIV D3: hi=q0·b ⇄ equal (q0,b) | TRUE | PASS 32/32 | 32 | div 0 (rare condition) |
| DIV wrong: no correction branch | WRONG | REJECTED 256/256 | 256 | maxdiv 3505 |
| DIV wrong: recip ⇄ equal-a/diff-b | WRONG | REJECTED 114/256 (0.445) | 256 | maxdiv 4.26e9; **strong regime** (\|Δq0\|≥2): 109/121 = 0.901 reject |
| MUL M1 p_ll ⇄ matching low halves | TRUE | PASS 256/256 | 256 | div 0 |
| MUL M2 p_lh ⇄ matching (al,bh) | TRUE | PASS 256/256 | 256 | div 0 |
| MUL M3 p_hl ⇄ matching (ah,bl) | TRUE | PASS 256/256 | 256 | div 0 |
| MUL wrong: low-limbs-only (no cross terms) | WRONG | REJECTED 256/256 | 256 | maxdiv 3.99e9 |
| ADD A1: raw-sum ⇄ same-sum pair | TRUE | PASS 256/256 | 256 | div 0 |
| CMP C1: control (same signed pair) | TRUE | PASS 256/256 | 256 | div 0 |
| CMP wrong: unsigned order | WRONG | REJECTED 256/256 | 256 | div 1 = full flip (0/1 output) |
| DISPATCH P1: onehot ⇄ same opcode, state free | TRUE | PASS 64/64 | 64 | div 0 |
| DISPATCH wrong: decode from residual AX | WRONG | REJECTED 60/64 (0.938) | 64 | maxdiv 4.05e9; 4 survivors are (IMM,LI) at imm=0/AX=0 where the two ops genuinely coincide |
| CAM K1: stored-set ⇄ equal latest value | TRUE | PASS 64/64 | 64 | div 0 |
| CAM wrong: first-write-wins | WRONG | REJECTED 64/64 | 64 | maxdiv 3.77e9 |
| CAM wrong: read-by-recency (no addr match) | WRONG | REJECTED 64/64 | 64 | maxdiv 3.85e9 |

All TRUE trees pass bitwise on every valid pair. All five required wrong stories are
rejected; none survives in its discriminating region.

## (c) Surprise findings (honest notes, not failures of TRUE trees)

1. **The ±1 correction gives DIV a basin of attraction.** The wrong-recip scrub
   (equal-a, different-b) is only rejected for 44.5% of uniform pairs — the single ±1
   correction step *absorbs* recip perturbations that move the raw quotient estimate by
   ≤1. In the strong regime (|est. q0 − true q| ≥ 2) rejection is 0.901, with the
   residual 10% being pairs where a·recip₂ rounds to the basin edge (recip rel-err
   ~2e-15 × q up to 2^32 ⇒ ±0.0086 wiggle at the round boundary). Lesson: **scrubbing
   power is a property of the pair distribution** — a self-correcting mechanism hides
   intermediate-level differences unless the interchange knocks the estimate outside
   the basin. The TRUE tree (D1, D3, D4) is unaffected because it conditions on exact
   intermediate equality.
2. **(IMM, LI) are scrub-indistinguishable at imm=0, AX=0**: IMM writes AX←0, LI reads
   mem[0]=ZFOD 0 — identical committed state. The wrong "dispatch-from-AX" story
   survives exactly those 4/64 pairs; this is a real degeneracy of the state space, not
   mechanism ambiguity (any other op pair, or AX≠0/mem[0]≠0, rejects immediately).
3. **No cross-unit dust in this substrate.** The feared 1e-30 log-sink dust
   (`exp(-1e30 - mx)` terms) underflows to *exactly* 0.0 in fp64, so every TRUE node is
   exactly (not approximately) interchangeable — all TRUE margins are div=0, no
   epsilon residue anywhere. (The dust concern is real only for the fp32 neural-block
   build, not the fp64 cell runtime.)
4. Correction-firing pairs are RARE under uniform sampling (~48.8-bit recip): the
   no-branch wrong hypothesis needed *targeted* near-integer-quotient pairs (small
   divisors 1..4096, a=k·b±{0,1}), mirroring the deployed battery. Uniform pairs would
   have falsely "passed" the wrong story — pair design matters (see also finding 1).

## (d) Sensitivity / power

- TRUE, full pass over n pairs ⇒ 95% upper bound on per-pair failure rate ≈ 3/n
  (rule of three): n=256 ⇒ <1.2%; n=64 ⇒ <4.7%; n=32 (D3, rare condition) ⇒ <9.4%.
  Scrubbing cannot prove correctness — it bounds the failure rate above.
- WRONG, full rejection over n pairs ⇒ survival < 3/n. Partial rejections are reported
  with Wilson 95% intervals (in the script output).
- Minimal pair-set: 1 pair suffices to FAIL a TRUE tree or to demonstrate a wrong
  story *can* be rejected; for a pass/reject *claim* the pairs must cover the
  condition's support and the mechanism's discriminating region (byte-boundary
  divisors, pow-2s, sign-straddling operands, overwritten addresses, imm=0
  degeneracies — all included above).

Scope note: the "READ head = RoPE position select" mechanism belongs to the neural
block build (c4_min), not this fp64 cell runtime; its analog here — CAM read by
address match vs recency — is the K1/W-recency pair, which passes/rejects as
documented. RoPE-head scrubbing on the neural substrate is future work.

Golden 174ece66/e50521f3/1c04c3fd untouched (analysis-only, off every build path).
