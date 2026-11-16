# Golden rebake — task tracker

Six weight-level defects found by the 1096 proof layer (docs/INTERP_VM1096_PROOF.md).
Status legend: [ ] open · [~] patch prepared + validated in scratch · [x] applied to the repo.

| # | defect | spec in INTERP_VM1096_PROOF.md | status |
|---|---|---|---|
| 1 | MUL NaN (L21 tail wrapper #43 overflows fp32 → NaN on every MUL) | §4c | [~] NaN gone (35/36→0/36); lookup-build MUL values still wrong → follow-up A |
| 2 | PUTCHAR collision (io_putchar band overlaps the PSH override; 14/16 nibbles wrong) | §4d | [~] fixed — P4 9/33→28/33 |
| 3 | IMM-A (imm ≥ 0x800000 zero-extends; ISA sign-extends) | IMM disposition | [~] partial — producing step sign-extends; bytes 2–3 dropped on later steps → follow-up B |
| 4 | IMM-B (AX byte-1 carry is a 16-value one-hot; high nibble truncated) | §6 / FX-8 spec | [~] fixed — FX-8 mismatches 11→0, P2 +3 pass |
| 5 | JMP (L20 preserve correctors relay nothing at taken JMP; AX byte0 wrong) | §4b | [~] AX lane fixed (jmp_forward_byteform passes); idx-form PC fork remains → follow-up C |
| 6 | JSR (return address = target+8, not jsr_idx+1) | §4b | [~] step-0 RA fixed (26→10); other LEV/frame classes remain → follow-up D |

Done when: each fix lowers through the declarative compiler, the full 1096 battery shows no
regressions, the per-defect step differentials pass, and the new state_dict hash is recorded.

## Status (2026-11-16)

Patches + evidence: `analysis/interp_vm1096/rebake/` (README has the per-defect table and
the apply commands). All six ON: state_dict `2d5c1da9` (lookup, reproduced independently),
`6c9f131e` (efficient). Flags off → `1c04c3fd` unchanged. Interp batteries: 0 pass→fail.
1096 stratified sample (≤40 steps): 104/118 done, 88 = 88 pass, 0 regressions (14 still running).
Not yet applied to `hf-release-consolidated` — that is the `[x]` step.

Follow-ups surfaced by the fixes:
- A. MUL arithmetic in the lookup build (hidden behind the NaN until now).
- B. AX bytes 2–3 cross-step hold (completes IMM-A).
- C. JMP index-form PC semantics fork (§4b, pre-existing).
- D. Nested-JSR LEV/frame classes.
