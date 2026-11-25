"""Reference-only census of the original compiler's live memory (no weights): steps, the step of
the first listing byte, live (non-zero latest-writer) store frames at that step and at exit, and
which 4 KiB pages the listing phase adds (out_word() mallocs a 16-byte digit buffer per listed
word and never frees it; every digit is a 1-byte SC frame).

    PYTHONPATH=. python3 analysis/selfhost_05b_levels/live_set_census.py > results/live_set_census.json
"""
import collections, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c4_min import run_selfhost_05b_levels as L          # noqa: E402
from c4_min import io05b_oracle as O, isa                # noqa: E402

out = {}
for s in ["oneliner", "ifelse", "loop"]:
    lk, inp, _ = L.compiler_inputs(L.SRCS[s][0], 1)
    m = O.Machine(lk["code"], "neural", inp)
    k, first, nout, snap = 0, None, 0, None
    writer, val = {}, {}
    while True:
        st = m.step()
        k += 1
        if st["mrow"] is not None:
            a, v = st["mrow"]
            for j in range(1 if st["op"] == isa.SC else 4):
                writer[(a + j) & 0xFFFFFFFF] = k
                val[(a + j) & 0xFFFFFFFF] = (v >> (8 * j)) & 255
        if st["event"] and st["event"][0] == "out":
            nout += 1
            if first is None:
                first = k
                snap = {b for b in writer if val[b]}
                live_first = len({writer[b] for b in snap})
        if st["halt"]:
            break
    new = collections.Counter(hex(b >> 12 << 12) for b in writer if val[b] and b not in snap)
    out[s] = dict(steps=k, first_output_step=first, stdout_bytes=nout,
                  live_frames_at_first_output=live_first,
                  live_frames_at_exit=len({f for b, f in writer.items() if val[b]}),
                  listing_phase_new_live_bytes_by_page=dict(new.most_common(6)))
print(json.dumps(out, indent=1))
