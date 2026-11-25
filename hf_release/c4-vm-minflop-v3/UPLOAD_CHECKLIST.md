# UPLOAD_CHECKLIST — `c4-vm-minflop-v2` → `alexlitz/llmvm-fp64`

*[draft — AI-written, pending review]* Prepared 2026-11-25 on branch `release/prep-2026-11-25`.
**Nothing here has been run.** Every command is for the owner to review and run; the
preparing agent made no Hugging Face or GitHub call. This file is excluded from the upload.

This is the PROPOSED SWAP: version 2 replaces version 1 as the next revision of the existing llmvm-fp64 repo. Every version-1 file path also exists in version 2, so a plain upload overwrites all of them (nothing stale remains). Tag the current remote state v1 first so version 1 stays downloadable (`revision="v1"`). Locally, the owner may then rename hf_release/c4-vm-minflop -> c4-vm-minflop-v1 and c4-vm-minflop-v2 -> c4-vm-minflop (directory rename only).

## 0. Local checks (no network)

```bash
cd hf_release/c4-vm-minflop-v2            # from the repository root, on the prepared commit
git status --short .            # must print nothing
sha256sum -c SHA256SUMS --quiet && echo 'all files match'
python3 ../../c4_release/analysis/release_prep/write_sha256sums.py . --check   # SHA256SUMS lists exactly the files to upload
```

Results of this package's own tests from a clean copy are in `c4_release/docs/RELEASE_PREP_2026_11_25.md`.

## 1. Log in and confirm the target repo is private

```bash
pip install -U 'huggingface_hub>=0.36'
huggingface-cli login            # or: hf auth login
python3 -c "from huggingface_hub import HfApi; i=HfApi().model_info('alexlitz/llmvm-fp64'); print('private =', i.private)"
#   must print: private = True. If the repo does not exist (RepositoryNotFoundError), create it private:
huggingface-cli repo create llmvm-fp64 --repo-type model --private
```

## 2. Keep the current remote state reachable

```bash
huggingface-cli tag alexlitz/llmvm-fp64 v1 -m "state before the v2 upload"
```

## 3. Upload

```bash
huggingface-cli upload alexlitz/llmvm-fp64 . . --repo-type model --private \
    --exclude "UPLOAD_CHECKLIST.md" ".gitignore" "__pycache__/*" "*/__pycache__/*" "*/*/__pycache__/*" "*.pyc" ".pytest_cache/*" \
    --commit-message "llmvm-fp64 v2: SP/BP pointer-wrap cell (no step bound), memory wording, card + CHANGELOG"
```

`--private` only matters if the repo does not exist yet; it never makes an existing repo public.

## 4. Tag and check what landed

```bash
huggingface-cli tag alexlitz/llmvm-fp64 v2 -m "llmvm-fp64 v2: SP/BP pointer-wrap cell (no step bound), memory wording, card + CHANGELOG"
D=$(mktemp -d)
huggingface-cli download alexlitz/llmvm-fp64 --repo-type model --revision v2 --local-dir "$D"
(cd "$D" && sha256sum -c SHA256SUMS --quiet && echo 'remote matches SHA256SUMS')
python3 -c "from huggingface_hub import HfApi; print('private =', HfApi().model_info('alexlitz/llmvm-fp64').private)"
```
