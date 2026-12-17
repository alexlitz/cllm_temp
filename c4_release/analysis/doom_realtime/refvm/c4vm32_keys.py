#!/usr/bin/env python3
"""c4vm32.py (the committed Python reference VM, imported read-only from c4_doom/id_port) with
the keys-mode host input rule, for cross-checking refvm (c4draft + the same rule).
*[draft -- AI-written, pending review]*
  python3 c4vm32_keys.py IMAGE.c4img WADDIR KEYS.bin N_FRAMES OUT.json
Host rule (doom_rt src/io.rs Host): batch 0 pending at boot; each completed frame line
(>= 100,000 bytes, 64-byte lowercase hex prefix) owes the next batch; a fd-0 READ takes up to n
pending bytes and only then appends the owed batches.  Batches missing from KEYS = [0xff, 0x00]."""
import hashlib, json, os, struct, sys
sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_doom/id_port")
import c4vm32  # noqa: E402

img, waddir, keys_path, nframes, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), os.path.abspath(sys.argv[5])
b = open(img, "rb").read()
assert b[:8] == b"C4IMG32\0"
n_code, n_data, data_base, stack_top, mem_size, n_argc = struct.unpack_from("<IIIIII", b, 8)
off = 32
code = []
for i in range(n_code):
    op, imm = struct.unpack_from("<bq", b, off + 9 * i)
    code.append((op & 0xff, imm))
off += 9 * n_code
data = b[off:off + n_data]; off += n_data
argc_at = {}
for i in range(n_argc):
    idx, ac = struct.unpack_from("<II", b, off + 8 * i); argc_at[idx] = ac
kb = open(keys_path, "rb").read()
batches, o = {}, 0
while o + 8 <= len(kb):
    k, l = struct.unpack_from("<II", kb, o); batches[k] = kb[o + 8:o + 8 + l]; o += 8 + l
batch = lambda k: batches.get(k, b"\xff\x00")

class KeysVM(c4vm32.C4VM32):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.pending = bytearray(batch(0)); self.owed = []; self.frames = 0
        self.line = bytearray(); self.hashes = []
    def after_output(self, bs):
        for c in bs:
            if c == 10:
                if len(self.line) >= 100000 and all(x in b"0123456789abcdef" for x in self.line[:64]):
                    self.frames += 1; self.owed.append(self.frames)
                    try:
                        self.hashes.append(hashlib.sha256(bytes.fromhex(self.line.decode("ascii"))).hexdigest())
                    except ValueError:
                        self.hashes.append(None)
                    if len(self.hashes) >= nframes:
                        json.dump({"what": "c4vm32.py + host input rule frame hashes",
                                   "frames": [{"k": i, "sha256": h} for i, h in enumerate(self.hashes)]}, open(out, "w"))
                        print(f"c4vm32_keys: {len(self.hashes)} frames -> {out}", flush=True)
                        os._exit(0)
                self.line = bytearray()
            else:
                self.line.append(c)
    def _sys_read(self, argv):
        fd, buf, n = argv[0], argv[1], argv[2]
        if fd == 0:
            take = min(n, len(self.pending))
            chunk = bytes(self.pending[:take]); del self.pending[:take]
            for k in self.owed:
                self.pending += batch(k)
            self.owed = []
            self.mem[buf:buf + len(chunk)] = chunk
            return len(chunk)
        return super()._sys_read(argv)
    def _sys_putchar(self, argv):
        r = super()._sys_putchar(argv)
        self.after_output(bytes([argv[0] & 0xff]))
        return r
    def _printf(self, argv):
        before = len(self.stdout)
        r = super()._printf(argv)
        self.after_output(bytes(self.stdout[before:]))
        return r

os.chdir(waddir)
vm = KeysVM(code, data=data, stdin=bytearray())
vm.progress_every = 0
while not vm.halted:
    vm.run(max_cycles=vm.cycle + 50_000_000, syscall_argc=argc_at)
print("halted before", nframes, "frames", file=sys.stderr)
sys.exit(1)
