# UPLOAD_CHECKLIST — `llmvm-qwen2.5-0.5b` → `alexlitz/llmvm-qwen2.5-0.5b`

*[draft — AI-written, pending review]* Prepared 2026-11-25 on branch `release/prep-2026-11-25`.
**Nothing here has been run.** Every command is for the owner to review and run; the
preparing agent made no Hugging Face or GitHub call. This file is excluded from the upload.

First upload of this model (the FEATURE_MATRIX records it as not uploaded). If the repo already has files, run step 2 first.

## 0. Local checks (no network)

```bash
cd hf_release/llmvm-qwen2.5-0.5b            # from the repository root, on the prepared commit
git status --short .            # must print nothing
sha256sum -c SHA256SUMS --quiet && echo 'all files match'
python3 ../../c4_release/analysis/release_prep/write_sha256sums.py . --check   # SHA256SUMS lists exactly the files to upload
```

Results of this package's own tests from a clean copy are in `c4_release/docs/RELEASE_PREP_2026_11_25.md`.

## 1. Log in and confirm the target repo is private

```bash
pip install -U 'huggingface_hub>=0.36'
huggingface-cli login            # or: hf auth login
python3 -c "from huggingface_hub import HfApi; i=HfApi().model_info('alexlitz/llmvm-qwen2.5-0.5b'); print('private =', i.private)"
#   must print: private = True. If the repo does not exist (RepositoryNotFoundError), create it private:
huggingface-cli repo create llmvm-qwen2.5-0.5b --repo-type model --private
```

## 2. (only if the repo already has files) keep them reachable

```bash
huggingface-cli tag alexlitz/llmvm-qwen2.5-0.5b pre-v2 -m "state before the v2 upload"
```

## 3. Upload

The index (`hf_release/README.md`) records the remote repo as holding a **placeholder**.
List what is there first:

```bash
python3 -c "from huggingface_hub import list_repo_files; print(list_repo_files('alexlitz/llmvm-qwen2.5-0.5b'))"
```

Any remote file that is not in `SHA256SUMS` would survive a plain upload. To make the
remote an exact mirror of this directory, add `--delete "*"` to the command below. With
`--delete "*"`, files that are being uploaded are kept and every other remote file is
removed in the same commit; `.gitattributes` is managed by the Hub.

```bash
huggingface-cli upload alexlitz/llmvm-qwen2.5-0.5b . . --repo-type model --private \
    --exclude "UPLOAD_CHECKLIST.md" ".gitignore" "__pycache__/*" "*/__pycache__/*" "*/*/__pycache__/*" "*.pyc" ".pytest_cache/*" \
    --commit-message "llmvm-qwen2.5-0.5b v2 (state-dict 8306321d, 915,996 non-zeros)"
```

`--private` only matters if the repo does not exist yet; it never makes an existing repo public.

## 4. Tag and check what landed

```bash
huggingface-cli tag alexlitz/llmvm-qwen2.5-0.5b v2 -m "llmvm-qwen2.5-0.5b v2 (state-dict 8306321d, 915,996 non-zeros)"
D=$(mktemp -d)
huggingface-cli download alexlitz/llmvm-qwen2.5-0.5b --repo-type model --revision v2 --local-dir "$D"
(cd "$D" && sha256sum -c SHA256SUMS --quiet && echo 'remote matches SHA256SUMS')
python3 -c "from huggingface_hub import HfApi; print('private =', HfApi().model_info('alexlitz/llmvm-qwen2.5-0.5b').private)"
```
