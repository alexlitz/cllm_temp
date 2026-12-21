"""(round 10) cProfile of a segment's CPU start-up (e1m1_faithful.gpu up to the seed tokens) from a reference
checkpoint.  *[draft -- AI-written, pending review]*
    startup_prof.py IMG CKPT"""
import cProfile
import os
import pickle
import pstats
import sys
import time

sys.path.insert(0, os.getcwd())
os.environ.setdefault("NS_FAST_SEED", "1")


def main():
    from c4_min.minparam_frames import e1m1_faithful as EF, doom_frames as D
    from c4_min.minparam_frames.e1m1_lanes import frame_ids, memory_words_np, seed_tokens_np
    from c4_min.minparam_frames.frref import FastRef
    import numpy as np
    img, ck = sys.argv[1], sys.argv[2]
    prog = EF.load_program(img, None, True)
    wad = EF.E.read_wad()

    def run():
        t = [time.time()]

        def m(k):
            now = time.time()
            print(k, round(now - t[0], 3))
            t[0] = now
        fr = FastRef(prog, EF.make_tool("script", "word", wad))
        m("fastref")
        stc = pickle.load(open(ck, "rb"))
        fr.load(stc["ref"])
        m("load")
        while True:
            f, ev = fr.step()
            if ev is None:
                break
        m("step")
        snap = D.Mem()
        snap.pages = fr.mem.pages
        m("pages")
        words = memory_words_np(type("S", (), {"mem": snap})(), prog, arrays=True)
        m("words")
        regs = dict(ax=fr.ax, sp=fr.sp, bp=fr.bp, stk=fr.mem.rw(fr.sp))
        ts = fr.tool.state()
        m("tool_state")
        si = EF.seam_state(words, ts, fr.n_input, list(f), fr.steps)
        m("seam")
        toks = np.concatenate([seed_tokens_np(words, regs), np.asarray(frame_ids(0, **regs), np.int64)])
        m("tokens")
        return toks
    run()
    cProfile.runctx("run()", globals(), locals(), "/dev/shm/w10/startup.prof")
    pstats.Stats("/dev/shm/w10/startup.prof").sort_stats("cumulative").print_stats(18)


main()
