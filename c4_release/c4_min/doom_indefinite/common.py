"""common.py — the LOOPING (interactive E1M1) Doom image on the min-param
machines: image loader, the per-frame input feed, frame detection + stdout
drain, the plain-bytes reference and the machine builders.

Everything in this file is DRIVER-SIDE.  It does not touch a stored weight and
it does not modify the shipped packages (they are imported).

The image is ``analysis/browser_webgpu/web/doom_interactive_level32.c4img``
(C4IMG32, built by ``analysis/browser_doom/build_interactive_image.py`` from
c4_doom's ``interactive_full`` port with C4_DOOM_BOOT=level).  Its main loop
never exits: each iteration reads one input batch from fd 0, runs one game tic,
renders, and prints the 320x200 frame as 128,000 hex characters + newline.

Input protocol.  ``build_interactive_image.run_reference`` (native ``c4vm32``),
the Rust verifier and the browser page all feed the batch for frame k —
scripted ``[type, keycode]`` records followed by the ``ff 00`` end-of-batch
record — when they NOTICE frame k-1, which is up to one run-slice (1M-5M
instructions) after its newline.  The program's next fd-0 read comes 56
instructions after the newline, so in all of them that read finds the stream
empty and batch k is consumed one tic later.  Here the same timing is a
deterministic function of the program's own behaviour: batch 0 is available at
start; the batch for frame k is appended immediately AFTER the first fd-0 read
that follows frame k-1's newline.  (A first version of this file appended it at
the newline itself; frames 0-7 matched the committed reference and frame 8, the
first with a key event, did not.)  The same rule runs on the reference and on
the machine, each from its OWN stdout and its own reads.

Stdout drain: a frame line is hashed and then removed from the stdout buffer
(reference and machine each drain their own buffer at their own frame event), so
the buffer does not grow by 128,001 bytes per frame.  A running sha256 over
every drained byte keeps the whole stream comparable.
"""
import hashlib
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C4MIN = os.path.abspath(os.path.join(HERE, ".."))
DM = os.path.join(C4MIN, "doom_minparam")
BCELL = os.path.join(C4MIN, "bytecell")
REPO = os.path.abspath(os.path.join(C4MIN, ".."))
for p in (DM, BCELL):
    if p not in sys.path:
        sys.path.insert(0, p)

IMG = os.path.join(REPO, "analysis", "browser_webgpu", "web",
                   "doom_interactive_level32.c4img")
REF_JSON = os.path.join(REPO, "analysis", "browser_doom",
                        "doom_interactive_level32_ref.json")
WAD_DIR = os.path.join(REPO, "analysis", "browser_webgpu", "web")
# Opt-in (wave 8): C4_DOOM_IMG / C4_DOOM_REF_JSON select another image with the same interface,
# e.g. the faithful image analysis/doom_fidelity/doom_fidelity.c4img (b0737433...) with its
# reference results/fidelity_script26_ref.json (frames keyed "k").  Unset = unchanged defaults.
IMG = os.environ.get("C4_DOOM_IMG", IMG)
REF_JSON = os.environ.get("C4_DOOM_REF_JSON", REF_JSON)
# Opt-in (wave 8 round 2, docs/DOOM_STEPS_OPT.md §8): C4_DOOM_FRAME_FMT=word decodes word-hex frame
# lines (the framebuffer as 16,000 little-endian words printed with printf "%08x": 8 chars = pixels
# 4j+3..4j).  A frame-line format, not an instruction.  Unset = the original two-hex-per-pixel line.
FRAME_FMT = os.environ.get("C4_DOOM_FRAME_FMT", "")


def frame_bytes(line: bytes) -> bytes:
    px = bytes.fromhex(line.decode("ascii"))
    if FRAME_FMT == "word" and len(px) == 64000:
        px = b"".join(px[i:i + 4][::-1] for i in range(0, 64000, 4))
    return px


def ref_frames(path=None):
    """{frame index: sha256} of a reference json (keys "frame" or "k")."""
    import json
    fr = json.load(open(path or REF_JSON))["frames"]
    return {int(f["frame"] if "frame" in f else f["k"]): f["sha256"] for f in fr}

MASK = 0xFFFFFFFF
READ, PRTF, PUTCHAR = 31, 33, 65

# the scripted input of build_interactive_image.DEFAULT_INPUT (doom keycodes)
RIGHT, LEFT, UP, FIRE = 0xae, 0xac, 0xad, 157
DEFAULT_INPUT = {
    8: [(0, RIGHT)], 12: [(1, RIGHT)],
    13: [(0, UP)], 17: [(1, UP)],
    18: [(0, LEFT)], 21: [(1, LEFT)],
    22: [(0, FIRE)], 23: [(1, FIRE)],
}
SCRIPT_PERIOD = 26


def _load_keys(path):
    """analysis/doom_fidelity/results/keys_*.bin: repeated (u32 batch, u32 len, bytes); a missing
    batch is ff 00 (as e1m1_faithful.load_keys / refvm_dump's KeyHost)."""
    b = open(path, "rb").read()
    i, d = 0, {}
    while i < len(b):
        k, n = struct.unpack_from("<II", b, i)
        i += 8
        d[k] = bytes(b[i:i + n])
        i += n
    return d


_KEYS = _load_keys(os.environ["C4_DOOM_KEYS"]) if os.environ.get("C4_DOOM_KEYS") else None


def batch_for_frame(k, loop_script=True):
    """Input bytes appended to fd 0 before frame k.  Frames 0..25 are exactly
    the committed reference's script; with ``loop_script`` the same 26-frame
    key pattern repeats for later frames (so long runs keep getting input)."""
    if _KEYS is not None:          # opt-in C4_DOOM_KEYS: a recorded key file, batch k verbatim
        return _KEYS.get(k, b"\xff\x00")
    kk = k % SCRIPT_PERIOD if (loop_script or k < SCRIPT_PERIOD) else -1
    out = bytearray()
    for ty, key in DEFAULT_INPUT.get(kk, []):
        out += bytes([ty, key])
    out += b"\xff\x00"
    return bytes(out)


def load_c4img(path=IMG):
    """C4IMG32 -> (code [(op, imm)], data bytes, argc_at {idx: argc}, header)."""
    b = open(path, "rb").read()
    assert b[:8] == b"C4IMG32\0", "not a C4IMG32 image"
    n_code, n_data, data_base, stack_top, mem_size, n_argc = \
        struct.unpack_from("<IIIIII", b, 8)
    off = 32
    code = [struct.unpack_from("<bq", b, off + 9 * i) for i in range(n_code)]
    code = [((op + 256) if op < 0 else op, imm) for op, imm in code]
    off += 9 * n_code
    data = b[off:off + n_data]
    off += n_data
    argc_at = dict(struct.unpack_from("<II", b, off + 8 * i) for i in range(n_argc))
    assert off + 8 * n_argc == len(b)
    hdr = dict(n_code=n_code, n_data=n_data, data_base=data_base,
               stack_top=stack_top, mem_size=mem_size, n_argc=n_argc,
               sha256=hashlib.sha256(b).hexdigest())
    return code, data, argc_at, hdr


class Host:
    """Host side of the interactive loop for ONE executor (reference or
    machine): the fd-0 feed, frame detection on that executor's stdout, and the
    stdout drain.  All of its fields are part of the state digest."""

    def __init__(self, stdout, loop_script=True):
        self.stdout = stdout             # the executor's own stdout bytearray
        self.loop_script = loop_script
        self.pending = bytearray(batch_for_frame(0, loop_script))
        self.owed = bytearray()          # appended to ``pending`` after the next read
        self.frames = 0                  # frames emitted so far
        self.scanned = 0                 # stdout bytes already scanned
        self.line_start = 0
        self.drained = 0                 # bytes removed from the buffer so far
        self.hash_hex = ""               # chained sha256 over every drained chunk
        self.on_read = None
        self.frame_shas = []             # (frame index, sha256 of the 64,000 px)
        self.stdin_reads = 0
        self.on_frame = None

    def read_stdin(self, n):
        chunk = bytes(self.pending[:n])
        del self.pending[:len(chunk)]
        self.pending += self.owed
        del self.owed[:]
        self.stdin_reads += 1
        if self.on_read:
            self.on_read(len(chunk))
        return chunk

    def after_output(self):
        """Call after the executor appended to stdout."""
        buf = self.stdout
        while True:
            nl = buf.find(b"\n", self.scanned)
            if nl < 0:
                self.scanned = len(buf)
                return
            line = bytes(buf[self.line_start:nl])
            self.scanned = self.line_start = nl + 1
            if len(line) >= 100000 and all(c in b"0123456789abcdef"
                                           for c in line[:64]):
                sha = hashlib.sha256(frame_bytes(line)).hexdigest()
                k = self.frames
                self.frame_shas.append((k, sha))
                self.frames += 1
                self.owed += batch_for_frame(self.frames, self.loop_script)
                # drain everything up to and including this frame's newline
                self.hash_hex = hashlib.sha256(
                    self.hash_hex.encode() + bytes(buf[:nl + 1])).hexdigest()
                self.drained += nl + 1
                del buf[:nl + 1]
                self.scanned = self.line_start = 0
                if self.on_frame:
                    self.on_frame(k, sha)

    def state(self):
        return dict(pending=bytes(self.pending), owed=bytes(self.owed), frames=self.frames,
                    scanned=self.scanned, line_start=self.line_start,
                    drained=self.drained, hash_hex=self.hash_hex,
                    stdin_reads=self.stdin_reads, loop_script=self.loop_script)

    def load_state(self, s):
        if "owed" in s:
            self.pending = bytearray(s["pending"])
            self.owed = bytearray(s["owed"])
        else:
            # checkpoint written by the first version AT a frame newline: what
            # it had appended at the newline is, under the corrected rule, owed
            self.pending = bytearray()
            self.owed = bytearray(s["pending"])
        self.frames = s["frames"]
        self.scanned = s["scanned"]
        self.line_start = s["line_start"]
        self.drained = s["drained"]
        self.hash_hex = s["hash_hex"]
        self.stdin_reads = s["stdin_reads"]
        self.loop_script = s["loop_script"]

    def digest_bytes(self):
        return repr((bytes(self.pending), bytes(self.owed), self.frames, self.drained,
                     self.hash_hex, self.stdin_reads)).encode()


SIGNED_DIVMOD = os.environ.get("LLMVM_SIGNED_DIVMOD", "0") == "1"


def make_reference_class():
    """Plain-bytes machine-ABI reference (bytecam.FlatM3) + the Host rules."""
    import bytecam
    _S2, _F2, FlatM3 = bytecam.make_replicas()

    class InteractiveRef(FlatM3):
        """DIV and MOD are executed UNSIGNED here — the version-1/2 machines'
        ISA semantics; signed division is then supplied by the translated stream
        (translate_signed.py).  With LLMVM_SIGNED_DIVMOD=1 (the signed-DIV/MOD
        machines, docs/SIGNED_DIVMOD.md) they are c4.c's SIGNED truncating
        division and the stream carries no bridge."""

        def step(self, argc_at):
            op = self.code[self.pc][0]
            if op == 28 or op == 29:
                self.pc += 1
                self.cycle += 1
                x, y = self.rw(self.sp), self.ax
                if y == 0:
                    self.ax = 0
                elif SIGNED_DIVMOD:
                    sx = x - (1 << 32) if x & 0x80000000 else x
                    sy = y - (1 << 32) if y & 0x80000000 else y
                    q = abs(sx) // abs(sy)
                    q = -q if (sx < 0) != (sy < 0) else q
                    self.ax = (q if op == 28 else sx - q * sy) & MASK
                else:
                    self.ax = (x // y if op == 28 else x % y) & MASK
                self.sp += 4
                return self.pc - 1, self.ax
            return super().step(argc_at)

        def __init__(self, tcode, data, stack_top, loop_script=True):
            super().__init__(tcode, data, stack_top=stack_top)
            self.host = Host(self.stdout, loop_script)

        def syscall(self, op, argv):
            if op == READ and argv[0] == 0:
                chunk = self.host.read_stdin(argv[2])
                for i, b in enumerate(chunk):
                    self.wb(argv[1] + i, b)
                return len(chunk)
            r = super().syscall(op, argv)
            if op == PUTCHAR or op == PRTF:
                self.host.after_output()
            return r

    return InteractiveRef


def _make_io(base):
    """The machine-side I/O boundary (run_machine_bc's DoomIOBC) + Host rules."""
    class InteractiveIO(base):
        def dispatch(self, op, ax, imm, mem_shim, pop):
            if op == READ:
                argc = int(imm or 0)
                sp = int(self._cur_sp)

                def arg(i):
                    return mem_shim.load_int(sp + 8 * (argc - 1 - i), 4) & MASK
                if arg(0) == 0:
                    chunk = self._host.read_stdin(arg(2))
                    self._vm.mem.io_write_bytes(arg(1), chunk)
                    return len(chunk)
            r = super().dispatch(op, ax, imm, mem_shim, pop)
            if op == PUTCHAR or op == PRTF:
                self._host.after_output()
            return r
    return InteractiveIO


def build(tcode, data, machine="fp64", stack_base=0x10000000, loop_script=True):
    """(vm, ref, adapter).  machine: 'fp64' / 'fp32' = the shipped package with
    the byte-coherent CAM view shim (driver-side); 'bytecell' = the fp64 machine
    with the designed byte-row memory cell (c4_min/bytecell), no shim."""
    import run_machine_bc as RMB
    adapter = RMB.use_machine("fp32" if machine == "fp32" else "fp64")
    instrs = [adapter.CIS.Instr(int(op), int(imm) & MASK) for op, imm in tcode]
    if machine == "bytecell":
        import bytecell
        VM = bytecell.make_vm_class()
        vm = VM(instrs, B=1, device="cpu", mask=MASK, files={}, stdin_bytes=b"",
                neural_stdin=True, audit=False)
        vm.mem.io_write_bytes(RMB.DATA_BASE, bytes(data))
        io_base = RMB._make_io_bc(adapter.RM.DoomIO)
    else:
        vm, io_base = adapter.make(instrs, data, "shim")
    io_cls = _make_io(io_base)
    old = vm.io
    new = io_cls.__new__(io_cls)
    new.__dict__.update(old.__dict__)
    new._doom_fds = {}
    new._next_fd = 3
    new._vm = vm
    new._host = Host(new.stdout, loop_script)
    vm.io = new
    adapter.set_regs(vm, 0, 0, stack_base, stack_base)
    Ref = make_reference_class()
    ref = Ref(tcode, bytes(data), stack_base, loop_script)
    return vm, ref, adapter


def memory_cells(vm, machine):
    """Number of live rows in the machine's runtime memory table."""
    if machine == "fp64":
        return len(vm.mem._map[0])
    if machine == "fp32":
        return len(vm.mem._srt_key[0])
    lane = vm.mem.core[0]                      # bytecell: bytes in touched pages
    pages = getattr(lane, "pages", None)
    if pages is None:
        pages = lane.flat.pages
    return len(pages) * 65536


def rss_mib():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
