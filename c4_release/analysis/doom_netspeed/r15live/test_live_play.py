"""(wave 15) CPU test of the live key orchestrator alone (no network, no GPU): the three spellings of the `file` key
source read a real keys.json; a key name the map does not know is logged and ignored and the source's thread goes on;
a batch is (type, code) pairs + `ff 00` with nothing in front; key_commit carries the held set; latency is counted to
the verification of frame k + 1; summary.json has measured.sustained.   *[draft — AI-written, pending review]*
usage: test_live_play.py     prints PROOF_RESULT: PROVEN|REFUTED ..."""
import json
import struct
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames import live_play as LP    # noqa: E402

bad = []


def check(name, cond, detail=""):
    if not cond:
        bad.append(f"{name} {detail}")


def write_keys(d, seq, keys):
    tmp = d / ".keys.tmp"
    tmp.write_text(json.dumps(dict(t=time.time(), seq=seq, keys=keys)))
    tmp.replace(d / "keys.json")


def run(spec_of):
    with tempfile.TemporaryDirectory(prefix="w15lp_", dir="/dev/shm") as td:
        d = Path(td) / "sess"
        other = Path(td) / "other"
        other.mkdir()
        spec, kd = spec_of(d, other)
        S = LP.LiveSession(d, lead=1, seconds=5.0, sources=[spec], info=dict(w=320, h=200), frames_before=1, log=lambda m: None)
        S.start(time.time())
        time.sleep(0.05)
        k = 1
        plan = [["up"], ["up", "comma"], ["up", "comma", "NoSuchKey"], ["up", "0", "period"], ["ctrl"], []]
        for i, keys in enumerate(plan):
            write_keys(kd, i + 1, keys)
            time.sleep(0.05)                           # the source polls every 2 ms
            S.verified(k)                              # frame k verified -> batches up to k + 1 + lead committed
            k += 1
            time.sleep(0.03)
        for _ in range(3):
            S.verified(k)
            k += 1
            time.sleep(0.03)
        alive = all(t.is_alive() for t in S.sources)
        summ = S.close(["x"] * k, None, 0, None, S.t0)
        ev = [json.loads(x) for x in open(d / "events.jsonl")]
        commits = [e for e in ev if e["event"] == "key_commit"]
        kev = [e for e in ev if e["event"] == "key_event"]
        unk = [e for e in ev if e["event"] == "key_unknown"]
        names = [(e["type"], e["key"]) for e in kev]
        want = [(0, "up"), (0, "comma"), (1, "comma"), (0, "0"), (0, "period"), (1, "0"), (1, "period"), (1, "up"), (0, "ctrl"), (1, "ctrl")]
        check(spec + " events", names == want, str(names))
        check(spec + " unknown logged", len(unk) == 2 and all(u["key"] == "nosuchkey" for u in unk), str(unk))   # press and release
        check(spec + " thread alive after an unknown name", alive)
        b = open(d / "commits.bin", "rb").read()
        recs, i = {}, 0
        while i < len(b) and len(recs) < summ["batches_committed"]:
            kk, n = struct.unpack_from("<II", b, i)
            recs[kk] = b[i + 8:i + 8 + n]
            i += 8 + n
        check(spec + " batch format", all(r.endswith(b"\xff\x00") and len(r) % 2 == 0 for r in recs.values())
              and recs[0] == b"\xff\x00" and any(r == bytes([0, 0xad]) + b"\xff\x00" for r in recs.values()), str({k_: r.hex() for k_, r in list(recs.items())[:8]}))
        pairs = [(r[j], r[j + 1]) for kk in sorted(recs) for r in [recs[kk]] for j in range(0, len(r) - 2, 2)]
        check(spec + " bytes == events", pairs == [(t, LP.KEYMAP[n_]) for t, n_ in want], str(pairs))
        check(spec + " held", [c["held"] for c in commits if c["keys"]][-1] == [] and any(c["held"] == ["comma", "up"] for c in commits), str([c["held"] for c in commits if c["keys"]]))
        # latency: an event of batch k -> verified_t[k + 1]
        lat_ok = True
        for c in commits:
            for t_e in c["times"]:
                tv = S.verified_t.get(c["k"] + 1)
                lat_ok = lat_ok and (tv is None or tv > t_e)
        lat = summ["latency_ms"].get(spec) or {}
        expect = sorted((S.verified_t[c["k"] + 1] - t_e) * 1000.0 for c in commits for t_e in c["times"] if (c["k"] + 1) in S.verified_t)
        check(spec + " latency to frame k+1", lat_ok and lat.get("n") == len(expect) and abs(lat.get("max", 0) - round(expect[-1], 1)) < 0.11,
              f"{lat} {expect[-1:]}")
        ms = (summ.get("measured") or {}).get("sustained") or {}
        check(spec + " measured.sustained", ms.get("frames") == len(S.verified_t) and ms.get("fps_whole_session") and "stalls" in ms, str(ms)[:200])
        info = json.loads((d / "info.json").read_text())
        check(spec + " info.first_frame", info.get("first_frame") == 1, str(info))
        return len(kev)


n = 0
n += run(lambda d, o: ("file", d))                      # DIR/keys.json of the session directory
n += run(lambda d, o: ("file:keys.json", d))
n += run(lambda d, o: (f"file:{o}", o))                 # another directory
n += run(lambda d, o: (f"file:{o}/keys.json", o))
print("PROOF_RESULT:", "REFUTED " + " | ".join(bad)[:1500] if bad else
      f"PROVEN four spellings of the file source read keys.json ({n} key events), unknown names logged and ignored with the thread alive, "
      "batches = pairs + ff 00, held sets, latency to frame k + 1, measured.sustained, info.first_frame")
raise SystemExit(1 if bad else 0)
