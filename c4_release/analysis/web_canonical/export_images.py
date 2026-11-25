#!/usr/bin/env python3
"""Export the two Doom programs the web page runs, and the reference digests of
their machine-ISA translations (the JS port of the translation is gated equal to
these).

* title: the halting title-screen image (c4_min/doom_nameeq_work/_doom_bytecode.pkl,
  the program of the 97.55M-step boot->HALT run, title line 2e883404), written in
  the C4IMG32 container the looping image already uses.
* e1m1: analysis/browser_webgpu/web/doom_interactive_level32.c4img (unchanged).

Translations: title -> vendor/translate.translate_doom (unsigned DIV/MOD, as in
doom_verify.py); e1m1 -> c4_min/doom_indefinite/translate_signed (as in
e1m1_verify.py).
"""
import hashlib, json, os, pickle, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "analysis", "speculation_all", "doom", "vendor"))
sys.path.insert(0, os.path.join(REPO, "c4_min", "doom_indefinite"))
from translate import translate_doom            # noqa: E402
from translate_signed import translate_doom_signed  # noqa: E402
import common as C                              # noqa: E402

PKL = ("/home/alexlitz/Documents/misc/c4_release/c4_release/c4_min/"
       "doom_nameeq_work/_doom_bytecode.pkl")
MASK = 0xFFFFFFFF


def write_c4img(path, code, data, argc_at, data_base=0x10000, stack_top=0x10000000):
    b = bytearray(b"C4IMG32\0")
    b += struct.pack("<IIIIII", len(code), len(data), data_base, stack_top,
                     stack_top + 0x100000, len(argc_at))
    for op, imm in code:
        b += struct.pack("<bq", op if op < 128 else op - 256, imm)
    b += bytes(data)
    for k in sorted(argc_at):
        b += struct.pack("<II", k, argc_at[k])
    open(path, "wb").write(b)
    return hashlib.sha256(b).hexdigest()


def tdigest(tcode):
    h = hashlib.sha256()
    for op, imm in tcode:
        h.update(struct.pack("<II", op & 0xFF, imm & MASK))
    return h.hexdigest()


def main():
    d = pickle.load(open(PKL, "rb"))
    out = os.path.join(HERE, "web", "doom_title.c4img")
    sha_t = write_c4img(out, d["code"], d["data"], d["argc_at"])
    code2, data2, argc2, hdr2 = C.load_c4img(out)
    assert code2 == [(o, i) for o, i in d["code"]] and data2 == bytes(d["data"]) \
        and argc2 == dict(d["argc_at"])
    tt, _ = translate_doom(d["code"], d["argc_at"])
    code, data, argc_at, hdr = C.load_c4img(C.IMG)
    te, _ = translate_doom_signed(code, argc_at)
    rep = dict(title=dict(c4img_sha256=sha_t, pkl=PKL, pkl_src_hash=d.get("src_hash"),
                          n_code=len(d["code"]), translated=len(tt),
                          translated_sha256=tdigest(tt)),
               e1m1=dict(c4img_sha256=hdr["sha256"], n_code=len(code), translated=len(te),
                         translated_sha256=tdigest(te), stack_top=hdr["stack_top"],
                         data_base=hdr["data_base"]))
    json.dump(rep, open(os.path.join(HERE, "results", "translation_reference.json"), "w"),
              indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
