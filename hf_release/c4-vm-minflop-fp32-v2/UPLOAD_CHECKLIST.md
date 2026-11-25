# UPLOAD_CHECKLIST — `c4-vm-minflop-fp32` → `alexlitz/llmvm-fp32`

*[draft — AI-written, pending review]* Prepared 2026-11-25 on branch `release/prep-2026-11-25`.
**Nothing here has been run.** Every command is for the owner to review and run; the
preparing agent made no Hugging Face or GitHub call. This file is excluded from the upload.

First upload (the FEATURE_MATRIX records it as packaged, not uploaded). The old push.sh created the repo WITHOUT --private (public by default) and was removed; use these commands.

## 0. Local checks (no network)

```bash
cd hf_release/c4-vm-minflop-fp32            # from the repository root, on the prepared commit
git status --short .            # must print nothing
sha256sum -c SHA256SUMS --quiet && echo 'all files match'
python3 ../../c4_release/analysis/release_prep/write_sha256sums.py . --check   # SHA256SUMS lists exactly the files to upload
```

Results of this package's own tests from a clean copy are in `c4_release/docs/RELEASE_PREP_2026_11_25.md`.

## 1. Log in and confirm the target repo is private

```bash
pip install -U 'huggingface_hub>=0.36'
huggingface-cli login            # or: hf auth login
python3 -c "from huggingface_hub import HfApi; i=HfApi().model_info('alexlitz/llmvm-fp32'); print('private =', i.private)"
#   must print: private = True. If the repo does not exist (RepositoryNotFoundError), create it private:
huggingface-cli repo create llmvm-fp32 --repo-type model --private
```

## 2. (only if the repo already has files) keep them reachable

```bash
huggingface-cli tag alexlitz/llmvm-fp32 pre-v1 -m "state before the v1 upload"
```

## 3. Upload

```bash
huggingface-cli upload alexlitz/llmvm-fp32 . . --repo-type model --private \
    --exclude "UPLOAD_CHECKLIST.md" ".gitignore" "__pycache__/*" "*/__pycache__/*" "*/*/__pycache__/*" "*.pyc" ".pytest_cache/*" \
    --commit-message "llmvm-fp32: memory-wording re-vendor, card refresh"
```

`--private` only matters if the repo does not exist yet; it never makes an existing repo public.

## 4. Tag and check what landed

```bash
huggingface-cli tag alexlitz/llmvm-fp32 v1 -m "llmvm-fp32: memory-wording re-vendor, card refresh"
D=$(mktemp -d)
huggingface-cli download alexlitz/llmvm-fp32 --repo-type model --revision v1 --local-dir "$D"
(cd "$D" && sha256sum -c SHA256SUMS --quiet && echo 'remote matches SHA256SUMS')
python3 -c "from huggingface_hub import HfApi; print('private =', HfApi().model_info('alexlitz/llmvm-fp32').private)"
```
