# Golden rebake — task tracker

Six weight-level defects found by the 1096 proof layer (docs/INTERP_VM1096_PROOF.md).
Status legend: [ ] open · [~] patch prepared + validated in scratch · [x] applied to the repo.

| # | defect | spec in INTERP_VM1096_PROOF.md | status |
|---|---|---|---|
| 1 | MUL NaN (L21 tail wrapper #43 overflows fp32 → NaN on every MUL) | §4c | [ ] |
| 2 | PUTCHAR collision (io_putchar band overlaps the PSH override; 14/16 nibbles wrong) | §4d | [ ] |
| 3 | IMM-A (imm ≥ 0x800000 zero-extends; ISA sign-extends) | IMM disposition | [ ] |
| 4 | IMM-B (AX byte-1 carry is a 16-value one-hot; high nibble truncated) | §6 / FX-8 spec | [ ] |
| 5 | JMP (L20 preserve correctors relay nothing at taken JMP; AX byte0 wrong) | §4b | [ ] |
| 6 | JSR (return address = target+8, not jsr_idx+1) | §4b | [ ] |

Done when: each fix lowers through the declarative compiler, the full 1096 battery shows no
regressions, the per-defect step differentials pass, and the new state_dict hash is recorded.
