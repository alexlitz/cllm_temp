# UPLOAD_CHECKLIST — `c4-vm-minflop` → `alexlitz/llmvm-fp64`

*[draft — AI-written, pending review]* Prepared 2026-11-25 on branch `release/prep-2026-11-25`.
**Nothing here has been run.** Every command is for the owner to review and run; the
preparing agent made no Hugging Face or GitHub call. This file is excluded from the upload.

This is the version ALREADY UPLOADED. Nothing to upload unless the swap to c4-vm-minflop-v2 is declined. Its card has two stale claims (see docs/RELEASE_PREP_2026_11_25.md §3): '567 nonzero weights' (the census is 217 stored / 444 unrolled) and speculation figures measured under the acceptance rule later found unsound. If version 2 is not swapped in, fix those two passages before any re-upload.

Verification of the local copy only:

```bash
cd hf_release/c4-vm-minflop
sha256sum -c SHA256SUMS --quiet && echo 'all files match'
```
