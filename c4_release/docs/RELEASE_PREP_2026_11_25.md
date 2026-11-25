# RELEASE_PREP_2026_11_25 — local release packages for the three canonical models

*[draft — AI-written, pending review]*

Branch `release/prep-2026-11-25` (off `minflop-canonical` 1053c4ca; merges
`release/llmvm-qwen05b` 906e88d1 and `release/llmvm-fp32` 218b8934). **Nothing was
uploaded or pushed. No Hugging Face or GitHub call was made.** Each package directory
has an `UPLOAD_CHECKLIST.md` with the exact commands for the owner to run. No stored
weight changed.

| package (local dir) | HF repo | state | upload decision |
|---|---|---|---|
| `hf_release/llmvm-qwen2.5-0.5b` (v2, `8306321d…`) | `llmvm-qwen2.5-0.5b` | STATE_05B | owner |
| `hf_release/c4-vm-minflop` (v1, the uploaded one) | `llmvm-fp64` | unchanged; tests pass; card has 2 stale claims (§3) | keep, or replace by v2 |
| `hf_release/c4-vm-minflop-v2` (SP/BP wrap) | `llmvm-fp64` (proposed swap) | STATE_V2 | owner (swap) |
| `hf_release/c4-vm-minflop-fp32` | `llmvm-fp32` | STATE_FP32 | owner |

BODY
