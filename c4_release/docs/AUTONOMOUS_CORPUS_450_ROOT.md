# 450/451 root cause: phase-magnitude blowup in the register-phase arithmetic

*[2026-11-21; probes preserved in `analysis/autonomous_qwen05b/probe_450*.py`]*

Both remaining corpus failures (loop_sum_0/1, ids 450/451) fail at the
IDENTICAL token index 12,516 (step 357, offset 21 = the STK byte0 row) at
~12.9k positions. Teacher-forced probes on the correct prefix localize the
chain:

1. **The target store is 24 tokens old and healthy**: the last store to
   `sp` happens at step 356 (`(0xFFE8, 105)`), and its key-side ADRB phasors
   are perfect (magnitude 1.0 on all eight nibbles). The read is NOT an aged
   key, so the recency-lane redesign and the periodic re-anchor designs both
   miss this failure.
2. **The memcam query is corrupted**: at the failing row, the query's MQB
   phasor magnitudes are `[9.8, 0, 0, 0, 48.9, 38.1, 1, 1]` instead of eight
   1.0s. Nibbles 1-3 carry no angle at all; 4-5 are over-scaled 38-49x.
   Because the content lanes sum phasor products, the exact-match row wins
   by only ~10K of 59.4M over a field of near-ties (top-6 within 0.01M):
   address discrimination is gone, LMATCH reads 0, LMV reads 0, the emitted
   byte is 0x00 (the absent-word value).
3. **Where it enters**: MQB is clean through hs[8] and corrupt from the
   L9-FFN output on the plain divmod build (hs[10] probe; from hs[9] with
   the phasecomp wrapper, whose L8 clear-units shift first-contact — the
   values are identical, and the plain build fails this same step, so the
   wrapper neither causes nor fixes it). The L9 input already shows the
   upstream cause: **QSPB (the SP register's phase band) ≈ 2.5** at the
   failing row vs ≪1 on a working row (step 330): an over-scaled
   register-phase write cascades into the MQB construction, whose
   coefficient-tuned SwiGLU gates overshoot (magnitudes 48.9) or saturate
   off (magnitudes 0).
4. **Why only step 357**: loop_sum's stack cycles 0xFFE4..0xFFFC every
   iteration — the phase-addition carry chains at all-F nibble patterns
   (E/F boundary ripples) hit a numeric corner at one specific iteration
   alignment. The same loop reads the same address fine at step 330
   (MQB magnitudes all 1.0).

**Fix directions (design work, not yet prototyped):**
- Clamp/renormalize the register-phase bands after each phase-add (the
  zeros show some MQB units gate OFF at over-scaled inputs — a renorm alone
  cannot recover lost angle; the clamp must live upstream at the QSPB-level
  writer).
- Reconstruct MQB from the AX byte token patterns via a byte->phase LUT
  (position- and magnitude-stable by construction) instead of accumulated
  phase copies.
- Both need the failing-unit gate dump (L7-L9, failing vs working step) as
  the next probe.
