"""E1M1 gameplay on the 35-byte frame networks: program, keyboard feed, reference.
*[draft — AI-written, pending review]*  Opt-in variant (docs/FRAMES_E1M1_MOE.md), built on the
Doom frame variant of docs/FRAMES_DOOM.md (fetch24 + ext_io + tool I/O + signed DIV/MOD +
unbounded positions).

Program.  The looping E1M1 image of the realtime pipeline
(`analysis/browser_webgpu/web/doom_interactive_level32.c4img`, sha256 34e412e3..., 574,721
c4vm32-ABI instructions; docs/DOOM_REALTIME_CANONICAL.md) goes through `doom_frames.prepare`:
the same mechanical ABI translation as the title program plus the result stubs.  No signed-divide
bridge: the frame builds execute c4.c's signed DIV/MOD natively (signed_divmod=True).

Keyboard feed.  The program reads one input batch per game tic from fd 0.  The rule is the one the
realtime pipeline, the Rust verifier and `c4_min/doom_indefinite/common.Host` use (gated against
the committed native-c4vm32 frame hashes there): batch 0 is pending at start; when a frame line
(>= 100,000 chars, hex prefix) ends on stdout, the batch for the next frame is OWED; the next fd-0
read takes its bytes from the pending buffer, then the owed bytes are appended.  Here fd-0 READ is
a tool request like any other: the host answers it from its pending buffer, and the bytes reach the
network as input rows at reserved positions.  The frame scan runs over the host's OWN stdout (the
PUTCHAR bytes the network emitted and the printf text the tool formatted), lazily at each fd-0 read
(equivalent: the owed batch only matters at the next read).  Frame lines are hashed
(sha256 of the 64,000 decoded bytes, as `common.Host`) and drained from the buffer.
"""
from __future__ import annotations

import array
import hashlib
import os
import json
import struct
from pathlib import Path
from typing import Dict, List, Optional

from . import doom_frames as D

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "analysis" / "browser_webgpu" / "web" / "doom_interactive_level32.c4img"
REF_JSON = ROOT / "analysis" / "browser_webgpu" / "web" / "doom_interactive_level32_ref.json"
WAD = ROOT / "analysis" / "browser_webgpu" / "web" / "doom1.wad"
IMG_SHA = "34e412e3cdee1962ce98963c3994cd4d718db55b632c4da40f7fa2d2f41388a8"
# the stubs' cursor word: E1M1 delivers more than 2^20 input bytes, so the title program's
# 0xD00000 would lie inside the delivered rows; 0xBFFFFC is just below the input section
# (Ref asserts Doom's own code never touches [0xBFFFFC, 0xE00000))
CUR_E1M1 = 0x00BFFFFC

# common.DEFAULT_INPUT / io.rs batch_for_frame (doom keycodes), period 26
RIGHT, LEFT, UP, FIRE = 0xAE, 0xAC, 0xAD, 157
SCRIPT = {8: [(0, RIGHT)], 12: [(1, RIGHT)], 13: [(0, UP)], 17: [(1, UP)],
          18: [(0, LEFT)], 21: [(1, LEFT)], 22: [(0, FIRE)], 23: [(1, FIRE)]}


def batch_for_frame(k: int) -> bytes:
    out = bytearray()
    for ty, key in SCRIPT.get(k % 26, []):
        out += bytes([ty, key])
    return bytes(out + b"\xff\x00")


def load_c4img(path: Path = IMG):
    b = Path(path).read_bytes()
    assert b[:8] == b"C4IMG32\0"
    n_code, n_data, data_base, stack_top, mem_size, n_argc = struct.unpack_from("<IIIIII", b, 8)
    off = 32
    code = [struct.unpack_from("<bq", b, off + 9 * i) for i in range(n_code)]
    code = [((op + 256) if op < 0 else op, imm) for op, imm in code]
    off += 9 * n_code
    data = b[off:off + n_data]
    off += n_data
    argc_at = dict(struct.unpack_from("<II", b, off + 8 * i) for i in range(n_argc))
    assert off + 8 * n_argc == len(b)
    hdr = dict(n_code=n_code, n_data=n_data, data_base=data_base, stack_top=stack_top,
               mem_size=mem_size, sha256=hashlib.sha256(b).hexdigest())
    return code, data, argc_at, hdr


def load_program(path: Path = IMG, expect_sha=IMG_SHA, compact=False):
    code, data, argc_at, hdr = load_c4img(path)
    assert expect_sha is None or hdr["sha256"] == expect_sha, "unexpected E1M1 image"
    # the frame programs place data at IN_BASE and the stack at STACK_TOP (doom_frames)
    from . import codec as C
    assert hdr["data_base"] == C.IN_BASE and hdr["stack_top"] == D.STACK_TOP, hdr
    prog = D.prepare(code, data, argc_at, cur=CUR_E1M1, compact=compact)
    prog["image"] = hdr
    return prog


def committed_frames() -> Dict[int, str]:
    r = json.loads(REF_JSON.read_text())
    return {int(f["frame"]): f["sha256"] for f in r["frames"]}


class BatchPending(Exception):
    """(wave 15, live keys) a frame line was decoded whose input batch the trusted orchestrator has not committed yet
    (`script.available(k)` is False): the DRAFTER publishes what it has and waits for the batch outside the tool
    (fastdraft.run_chunk); the line is scanned again once the batch is there.  Raised before anything is recorded."""

    def __init__(self, k):
        super().__init__(f"input batch {k} not committed yet")
        self.k = k


class E1M1Tool(D.DoomTool):
    """DoomTool + the interactive host rule on fd 0 (module docstring)."""

    def __init__(self, wad: bytes, script=batch_for_frame):
        super().__init__(files={"doom1.wad": wad}, stdin=b"")
        self.script = script
        self.pending = bytearray(script(0))
        self.owed = bytearray()
        # (opt-in LLMVM_FRESH_INPUT=1) the READ after frame line k returns batch k + 1, not batch k: the keys collected when
        # frame k was accepted reach the next tic instead of the one after it.  Another host input rule, so another stream.
        self.fresh = os.environ.get("LLMVM_FRESH_INPUT") == "1"
        self.frames: List[str] = []        # sha256 of each frame's 64,000 decoded bytes
        self.scanned = 0                   # stdout bytes already scanned (after the last drain)
        self.drained = 0
        self.hash_hex = ""                 # chained sha256 over every drained chunk
        self.fd0_reads = 0
        self.on_frame = None
        self.planar = False                # lean images: planar hex line (decode_frame_line)
        self.frame_bytes_by_k = {}         # (wave 15) the last RING_K decoded frames' 64,000 bytes by frame number

    def scan(self):
        buf = self.stdout
        while True:
            nl = buf.find(b"\n", self.scanned)
            if nl < 0:
                self.scanned = len(buf)
                return
            line = bytes(buf[:nl])
            self.scanned = nl + 1
            if len(line) >= 100000 and all(c in b"0123456789abcdef" for c in line[:64]):
                need = len(self.frames) + 1             # the input batch this frame line makes the host owe next
                avail = getattr(self.script, "available", None)     # (wave 15) only a live session's script has it
                if avail is not None and not avail(need):
                    self.scanned = 0                    # nothing recorded: the line is scanned again once batch k is there
                    raise BatchPending(need)
                fb = decode_frame_line(line, self.planar)
                self.last_frame_bytes = fb
                self.frame_bytes_by_k[len(self.frames)] = fb        # (wave 15) k = the frame's number
                self.frame_bytes_by_k.pop(len(self.frames) - self.RING_K, None)
                sha = hashlib.sha256(fb).hexdigest()
                self.frames.append(sha)
                self.owed += self.script(len(self.frames))
                if self.on_frame:
                    self.on_frame(len(self.frames) - 1, sha)
            # drain every complete line (frame or text); a running hash keeps the stream
            self.hash_hex = hashlib.sha256(self.hash_hex.encode() + bytes(buf[:nl + 1])).hexdigest()
            self.drained += nl + 1
            del buf[:nl + 1]
            self.scanned = 0

    def printed_frame(self):
        """the 64,000 bytes of a complete frame line printed but not yet scanned (the scan is at the next READ), or None"""
        a = self.scanned
        while (nl := self.stdout.find(b"\n", a)) >= 0:
            if nl - a >= 100000 and all(c in b"0123456789abcdef" for c in self.stdout[a:a + 64]):
                return decode_frame_line(bytes(self.stdout[a:nl]), self.planar)
            a = nl + 1
        return None

    RING_K = 64

    def frame_bytes(self, k):
        """(wave 15) frame k's decoded 64,000 palette indices if still in the ring (the last RING_K frames)"""
        return self.frame_bytes_by_k.get(k)

    def handle(self, op, argc, sp, mem):
        if op == D.READ:
            argv = [mem.rw(sp + self.slot * (argc - 1 - k)) for k in range(argc)]
            if argv[0] == 0:
                self.n_calls += 1
                self.scan()
                n = argv[2]
                if self.fresh and self.owed:
                    if self.pending == b"\xff\x00":      # the idle batch a frame-0 checkpoint still holds (Doom stops at ff)
                        del self.pending[:]
                    self.pending += self.owed
                    del self.owed[:]
                chunk = bytes(self.pending[:n])
                del self.pending[:len(chunk)]
                self.pending += self.owed
                del self.owed[:]
                self.fd0_reads += 1
                return (len(chunk) & D.M32).to_bytes(4, "little") + chunk
        return super().handle(op, argc, sp, mem)

    def state(self):
        st = super().state()
        st.update(pending=bytes(self.pending), owed=bytes(self.owed), frames=list(self.frames),
                  scanned=self.scanned, drained=self.drained, hash_hex=self.hash_hex,
                  fd0_reads=self.fd0_reads)
        return st

    def load(self, st):
        super().load(st)
        self.pending, self.owed = bytearray(st["pending"]), bytearray(st["owed"])
        self.frames, self.scanned = list(st["frames"]), st["scanned"]
        self.drained, self.hash_hex, self.fd0_reads = st["drained"], st["hash_hex"], st["fd0_reads"]


def decode_frame_line(line: bytes, planar) -> bytes:
    """The 64,000 framebuffer bytes of a frame line.  Original image: 128,000 hex chars, two per
    pixel (high nibble first).  Lean images (planar): the low-nibble plane (64,000 hex chars)
    then the high-nibble plane: pixel i = hex(line[64000 + i]) * 16 + hex(line[i]).
    planar == "word" (opt-in, word-hex images, docs/DOOM_STEPS_OPT.md §8): the line is the
    framebuffer read as 16,000 little-endian 32-bit words, each printed by printf "%08x" (the
    existing printf conversion of the tool I/O); 8 chars = pixels 4j+3, 4j+2, 4j+1, 4j."""
    if planar == "word":
        assert len(line) == 128000, len(line)
        w = bytes.fromhex(line.decode("ascii"))
        a = array.array("I", w)
        assert a.itemsize == 4
        a.byteswap()
        return a.tobytes()
    if not planar:
        return bytes.fromhex(line.decode("ascii"))
    assert len(line) == 128000, len(line)
    inter = bytearray(128000)
    inter[0::2] = line[64000:]
    inter[1::2] = line[:64000]
    return bytes.fromhex(inter.decode("ascii"))


def read_wad() -> bytes:
    return D.read_wad(WAD)


def make_ref(prog, wad: Optional[bytes] = None):
    return D.make_ref(prog, tool=E1M1Tool(wad if wad is not None else read_wad()))
