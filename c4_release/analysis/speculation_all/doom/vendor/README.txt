Byte-identical copies of c4_min/doom_minparam/{translate,m2_probe,m3_translate_check,
bytecam,run_machine,run_machine_bc}.py from branch test/doom-on-minparam (ff75f983),
except run_machine.py's package path, which points at this worktree's
hf_release/c4-vm-minflop (diff -rq: identical to the doom-minparam copy).

fix/spec-verifier-soundness (2026-11-24) local changes, no longer byte-identical:
  bytecam.py      bulk_load_pages REPLACES the lane state (pages + cells cleared first);
                  was an overlay that kept stale cells on a non-fresh CAM (proof job
                  ca-verify-shim-resume-cex).  Same change in c4_min/doom_minparam/bytecam.py.
  run_machine.py  package path is now relative to this checkout (was a hard-coded path
                  into the removed worktree speculation-all).
