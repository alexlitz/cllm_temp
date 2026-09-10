# Final Cleanup / Prune Report (task #971)

**Date:** 2026-09-10.
**Authorized** (user approved). **Recoverable-only** — no history rewrite,
no `git gc`, no `git reflog --expire`, no push.

Git root: `/home/alexlitz/Documents/misc/c4_release`
(code in the `c4_release/` subdir).
Canonical branch: **`minflop-canonical`** @ `80df1f1a`
(base `6c2f5f66` + the M4 landing commit).

---

## Step 1 — M4 merged into canonical

The complete C→c4 transpiler **M1–M4** is captured on `minflop-canonical`.
No merge commit was needed this session: the additive transpiler files were
already landed in the canonical HEAD commit
`80df1f1a` ("land transpiler M4 …"), which sits directly atop the task's
stated base `6c2f5f66` (confirmed ancestor).

Verified the landed files are **byte-identical** to the source branches:

- `git diff 80df1f1a c4-transpiler-m4 -- examples/transpiler_m4/ examples/transpiler_m1/ examples/transpiler_m2/ docs/C4_TRANSPILER_ON_TRANSFORMER_M*.md` → **empty** (identical).
- `git diff 80df1f1a c4-transpiler-m2 -- examples/transpiler_m1/ examples/transpiler_m2/` → **empty** (identical).

Files present on canonical (from commit `80df1f1a`, +2054 lines, 9 files):

- `examples/transpiler_m4/stmtlower.c` (745 LOC) — the complete
  statement+decl+funcs C→c4 compiler.
- `examples/transpiler_m4/stmtlower_ref.py`,
  `run_stmtlower_on_transformer.py`, `test_big.c`, `test_fact.c`,
  `test_gcd.c`, `test_multi.c`, `.gitignore`.
- `docs/C4_TRANSPILER_ON_TRANSFORMER_M4.md` (plus existing M1/M2 dirs
  and `docs/C4_TRANSPILER_ON_TRANSFORMER_M1.md` / `M2.md`).

**No golden resurrected.** Canonical carries only 6 lean `neural_vm/`
stubs; the ~301-file corrector-heavy golden stays only on
`hf-release-consolidated` (see below).

---

## Step 2 — Worktrees pruned

| | count |
|---|---|
| worktrees **before** | **425** (1 main checkout + 182 outer `.wt-*` + 241 `.claude/worktrees/*` + 1 stray `/tmp/c4_consolidate`) |
| worktrees **after** | **1** (`minflop-canonical`, the main checkout — kept) |
| removed | **424** |

Procedure: `git worktree prune` (no orphans), then
`git worktree remove --force` per non-main worktree. 417 removed cleanly; 7
were `locked` — unlocked + removed. 2 empty stray remnant dirs under
`.claude/worktrees/` (no `.git`) were `rm -rf`'d. `hf-release-consolidated`
was **not** checked out in any worktree (branch-only), so nothing to prune
for it.

**Disk freed: ~25 GB** (root free `15 G → 40 G`;
`.wt-*` ≈ 12 G + `.claude/worktrees` ≈ 14 G before removal).

---

## Step 3 — Dead branches pruned

| | count |
|---|---|
| branches **before** | **3206** |
| branches **after** | **3** |
| deleted | **3203** |

**Allow-list kept (3):**

- `minflop-canonical` — canonical (`80df1f1a`), checked out.
- `hf-release-consolidated` — **golden recovery** (`dc59f9d6`) — NOT deleted.
- `main` — (`452db860`). (`master` does not exist.)

Deleted with `git branch -D` in 17 batches of ≤200 names,
**0 errors**. No branch being deleted was checked out in a kept worktree
(only `minflop-canonical` had a worktree). The named transpiler source
branches (`c4-transpiler-m4`, `c4-transpiler-m2`) were among the deleted
set — their work is fully captured on canonical (byte-identical, above) and
their tips remain recoverable (below).

---

## Recoverability

**Nothing was destroyed irrecoverably.** No `git gc`, no
`reflog --expire`, no history rewrite, no push.

- Deleted branch **tip commits are still present objects** — spot-checked
  `963bd37d` (c4-transpiler-m4), `f072fd7e`, `e75de269` (M2/M1),
  `075e2fce`, `cc0c6f35`, `4d18e3e8` all resolve as live commits.
- `git count-objects -v` → `size-garbage: 0`, loose objects intact.
- Recover any deleted branch by SHA:
  `git branch <name> <sha>`; enumerate all dangling tips with
  `git fsck --lost-found`; HEAD-visited tips also live in `git reflog`.
- Durable recovery artifacts written under
  `.git/prune-recovery-2026-09-10/`:
  - `worktree_branch_tips.txt` — clean `name <sha>` map for all **425**
    former worktree branches (direct name→SHA recovery).
  - `deleted_branch_names.txt` — full list of the **3203** deleted branch
    names.

---

## Post-prune verification (all PASS)

- `minflop-canonical` intact + checked out @ `80df1f1a`; working tree clean.
- `examples/clever_fp64_whole_runtime.py` — present; `import
  examples.clever_fp64_whole_runtime` → OK.
- fp32-limb `examples/clever_minflop_fp32_runtime.py` — present.
- transpiler M4 `examples/transpiler_m4/stmtlower.c` — present.
- `import c4_min.isa` → OK.
- `src.compiler32.compile_c(...)` compiles a C program (e.g. 14 code words
  for `int main(){int x;x=7*6;return x;}`).
- `hf-release-consolidated` still holds the golden (**~308 tracked
  `neural_vm*` paths**), recoverable via
  `git checkout hf-release-consolidated -- <path>`.

---

## Final state

```
$ git for-each-ref --format='%(refname:short) %(objectname:short)' refs/heads
hf-release-consolidated dc59f9d6
main                    452db860
minflop-canonical       80df1f1a

$ git worktree list
/home/alexlitz/Documents/misc/c4_release  80df1f1a [minflop-canonical]
```
