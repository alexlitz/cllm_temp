"""startup.py TAG ...: the per-run start-up through a persistent pair: per segment the job's run span, the first frame, the phase
marks (checkpoint load, prefix memo, seed tokens, verifier, device copies, seed feed, run start, seam), the H2D copy's duration
per chunk (when NS14_UPLOAD_T=1), the drafter reset's cost; the tool-level decode / with-start-up fps and the start-up seconds."""
import glob
import json
import sys

for tag in sys.argv[1:]:
    for f in sorted(glob.glob(f"/home/alexlitz/c4_runs/wave14_netspeed_two_workers/results/segments_walk2*_fp32_{tag}.json")):
        if "_seg" in f.split("/")[-1]:
            continue
        r = json.load(open(f))
        print(f"{tag}: decode {r.get('verified_fps_decode_span')} / start-up {r.get('verified_fps_wall_span')} fps; decode span {r.get('decode_span_s')} s, "
              f"wall span {r.get('wall_span_s')} s -> start-up overhead {round(r.get('wall_span_s', 0) - r.get('decode_span_s', 0), 3)} s")
        for s in r.get("segments", []):
            sf = f.replace(".json", f"_seg{s['i']}.json")
            try:
                q = json.load(open(sf))
            except Exception:                                  # noqa: BLE001
                continue
            ph = q.get("phase_marks", {})
            hs = q.get("host_stats", {})
            fv = q.get("frames_verified", [])
            nch = hs.get("v11_rec_chunks", 0) + hs.get("v14_mlazy_chunks", 0)
            t0, t1 = q["run_t_abs"]
            marks = {k: ph[k] for k in ("ref_ckpt", "prefix", "seed_tokens", "verifier", "prefix_copies", "load_cpu_runner", "seed_feed", "run_start",
                                          "seam_mem", "seam_state", "seam_write") if k in ph}
            print(f"   seg {s['i']} {s['dev']}: job call {q.get('total_s')} s | run span {t1 - t0:.3f} s | first frame {fv[0]['seg_wall_s']:.2f} s after run start, "
                  f"last {fv[-1]['seg_wall_s']:.2f} | phases {marks}"
                  + (f" | seed chunk kernel times {ph.get('seed_chunk_t')}" if ph.get("seed_chunk_t") else "")
                  + (f" | H2D copy {hs['upload_dev_ms'] / max(hs.get('upload_dev_n', 1), 1):.2f} ms per chunk" if hs.get("upload_dev_n") else ""))
