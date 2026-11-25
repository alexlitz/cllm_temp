# Frame networks: arbitrary positions + bounded KV cache

*[draft — AI-written, pending review]*

Branch `feat/frames-unbounded-eviction` (off `minflop-canonical` 903de11e), 2026-11-25.
Code: `c4_min/minparam_frames/` (`core.py` Runner, `frame.py`, `evict.py`, `long_run.py`,
`proofs/check_unbounded.py`). The existing builds are untouched (fingerprints `67c15c67`, `6844352e`,
I/O `74cb0371`/`bd21c0c4`/`fe150408`/`ffb07cc1` reproduce). The *unbounded* builds are new
versions: `fp64.build(unbounded=True)` / `fp32.build(unbounded=True)` (+ `io=`).

RESULTS_PLACEHOLDER
