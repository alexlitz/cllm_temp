# H.264 on the native c4 VM

Minimal H.264 BASELINE (CAVLC, intra-only I-slice, no B-frames) decoder that
decodes real x264 bitstreams BYTE-EXACT vs ffmpeg while running on the native
`./c4` VM (the same VM that runs id's Doom byte-exact).

- `h264ref.c`      full-C reference decoder (algorithm lock)
- `h264c4.c`       strict-c4-subset decoder -> runs on `../../../c4_doom/c4`
- `h264c4_prof.c`  compile_c-compatible copy (void->int) for profiling
- `measure_c4.py`  c4-instruction profiler + serial-CAVLC / parallel-recon split
- `clip/`          tiny CAVLC test clips + ffmpeg byte-exact reference YUVs

See `../docs/H264_ON_C4_2026_09_06.md` for the baseline results, the step-count
profile, and the transformer-mapping implication.

Resolution scaling (QCIF/CIF/480p/720p, all byte-exact in `nC 0..3` scope) +
the transformer decode-fps projection: `../docs/H264_RESOLUTION_SCALING_2026_09_06.md`.
The `clip/res_*.264` clips + `prof/prof_*.txt` captured splits back it.

## Run
    # byte-exact on the native c4 VM:
    ../../../c4_doom/c4 h264c4.c clip/nodbk16.264 out.yuv > c4.out
    head -c 384 c4.out | cmp - clip/nodbk16_ref.yuv    # identical

    # serial/parallel profile:
    python3 measure_c4.py clip/grad_d.264 clip/grad_d_ref.yuv
