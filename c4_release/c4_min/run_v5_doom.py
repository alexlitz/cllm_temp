"""Doom boot on the 0.5B v5 tool-mode build (docs/REBUILD_05B_V5_UNBOUNDED.md §12.6).

Program: the 0.5B Doom image (c4_min/doom_image_05b: the fp64 runs' translated Doom, start stub, initial-
memory section; 880,217 instructions).  Each syscall site (OPEN/READ/CLOS/PRTF/LSEEK/FSTAT/GETCHAR/PUTCHAR,
DoomIO's argument layout: args at 8-byte spacing above the site's SP) becomes JSR to an appended stub that
issues ONE tool request (carrier op OPEN, imm = kind << 8 | argc; the frame ends with T_TOOL_CALL) and reads
the result back from the delivery (delivery-relative input, DLEN = 0: result word at 0xC00000, data after it):

  generic : ENT 0; OPEN k; IMM 0xC00000; LI; LEV                                  (AX = result)
  FSTAT   : ... ; result; then *(stbuf) = size word from the delivery
  READ    : loop { request (host returns <= CH bytes of what is left of n at buf); copy them into buf
            with LI/SI words then LC/SC bytes; advance buf/n in the caller's arg slots } -> total.

The host (DoomHost) performs the call exactly as the fp64 runs' DoomIO does (same files, fds from 3, lseek,
fstat = file size, printf formatter, getchar = EOF, putchar), reading arguments from the memory the model's
own tokens wrote.  The reference is io05b_oracle (tool mode, relative deliveries) with its own DoomHost.
Code paging: the prompt holds page 0; every page loads at its natural slots on demand (BoundedVM.paging).
Every emitted token is compared with the reference; the run stops at the first divergence and checkpoints.

  python -m c4_min.run_v5_doom --npz V5TOOL.sparse.npz --max-steps N --checkpoint CK --output OUT.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_v5_doom', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
os.environ['LLMVM_IO_DELIVERY'] = 'relative'
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)
import torch  # noqa: E402

M32 = 0xFFFFFFFF
WAD = Path('/home/alexlitz/Documents/misc/c4_doom/id_port/doom1.wad')
K_OPEN, K_READ, K_CLOS, K_PRTF, K_LSEEK, K_FSTAT, K_GETC, K_PUTC = range(8)
SYSOPS = {30: K_OPEN, 31: K_READ, 32: K_CLOS, 33: K_PRTF, 40: K_LSEEK, 41: K_FSTAT, 64: K_GETC, 65: K_PUTC}
CH = 1016                      # data bytes per READ delivery (1,020 rows incl. the 4 result rows < N_MAX)


def _sx(v):
    return v - (1 << 32) if v & 0x80000000 else v


class DoomHost:
    """The tool runner: DoomIO's services (analysis/speculation_all/doom/vendor/run_machine.py)."""
    wants_bp = True

    def __init__(self, files):
        self.files = dict(files)
        self.fds = {}
        self.next_fd = 3
        self.stdout = bytearray()
        self.log = []

    def handle(self, op, imm, sp, mem, bp=None):
        from . import autonomous_qwen05b_io as IO
        from .io05b_run import cstring
        from .run_doom_fmt import doom_format
        kind, argc = (imm >> 8) & 0xFF, imm & 0xFF
        rd = lambda a: sum(mem.get((a + j) & M32, 0) << (8 * j) for j in range(4))
        arg = lambda i: rd(bp + 8 + 8 * (argc - 1 - i))
        data = b''
        if kind == K_OPEN:
            path = cstring(mem, arg(0)).decode('latin-1')
            if path in self.files:
                r = self.next_fd
                self.fds[r] = [self.files[path], 0]
                self.next_fd += 1
            else:
                r = M32
            call = dict(call='open', path=path)
        elif kind == K_READ:
            fd, n = arg(0), arg(2)
            if fd in self.fds:
                buf, pos = self.fds[fd]
                data = buf[pos:pos + min(n, CH)]
                self.fds[fd][1] += len(data)
                r = len(data)
            else:
                r = M32
            call = dict(call='read', fd=fd, n=n)
        elif kind == K_CLOS:
            self.fds.pop(arg(0), None)
            r = 0
            call = dict(call='close')
        elif kind == K_LSEEK:
            fd, off, wh = arg(0), _sx(arg(1)), arg(2)
            if fd in self.fds:
                buf, pos = self.fds[fd]
                pos = {0: off, 1: pos + off, 2: len(buf) + off}[wh]
                self.fds[fd][1] = pos
                r = pos & M32
            else:
                r = M32
            call = dict(call='lseek', fd=fd, off=off, whence=wh)
        elif kind == K_FSTAT:
            fd = arg(0)
            if fd in self.fds:
                r = 0
                data = len(self.fds[fd][0]).to_bytes(4, 'little')
            else:
                r = M32
            call = dict(call='fstat', fd=fd)
        elif kind == K_PRTF:
            fmt = cstring(mem, arg(0))
            text = doom_format(fmt, [arg(i) for i in range(1, argc)], lambda a: cstring(mem, a).decode('latin-1'))
            self.stdout += text
            r = len(text)
            call = dict(call='printf', text=text.decode('latin-1'))
        elif kind == K_PUTC:
            self.stdout.append(arg(0) & 0xFF)
            r = arg(0)
            call = dict(call='putchar')
        elif kind == K_GETC:
            r = M32
            call = dict(call='getchar')
        else:
            raise ValueError(kind)
        call['result'] = r
        self.log.append(call)
        r &= M32
        return [IO.T_IS((r >> (8 * j)) & 255) for j in range(4)] + [IO.T_IS(b) for b in data]


def link_doom(code, isa, IO):
    """syscall sites -> JSR stubs (appended; no address moves)."""
    code = list(code)
    S = IO.STDIN_BASE
    I = isa.Instr
    stubs = {}
    sites = 0
    n0 = len(code)
    for idx in range(n0):
        op = code[idx].op
        if op not in SYSOPS:
            continue
        kind, argc = SYSOPS[op], code[idx].imm & 0xFF
        key = (kind, argc)
        if key not in stubs:
            base = len(code)
            stubs[key] = base
            req = I(isa.OPEN, (kind << 8) | argc)
            if kind == K_READ:
                assert argc == 3, argc
                # locals: total (LEA -1), r (LEA -2), k (LEA -3); args: n LEA 2, buf LEA 4, fd LEA 6
                P = [('ENT', 3), ('LEA', -1), ('PSH', 0), ('IMM', 0), ('SI', 0)]
                loop = base + len(P)
                P += [('OPEN', (kind << 8) | argc), ('LEA', -2), ('PSH', 0), ('IMM', S), ('LI', 0), ('SI', 0),
                      # r == 0 or r == -1 (>= 2^31): done
                      ('PSH', 0), ('IMM', 0), ('EQ', 0)]
                bz_ok = len(P)
                P += [('BNZ', 0), ('LEA', -2), ('LI', 0), ('PSH', 0), ('IMM', 0x80000000), ('AND', 0)]
                bz_ok2 = len(P)
                P += [('BNZ', 0), ('LEA', -3), ('PSH', 0), ('IMM', 0), ('SI', 0)]
                wloop = base + len(P)
                # while k + 4 <= r: *(int*)(buf + k) = *(int*)(S + 4 + k); k += 4
                P += [('LEA', -3), ('LI', 0), ('PSH', 0), ('IMM', 4), ('ADD', 0), ('PSH', 0), ('LEA', -2), ('LI', 0),
                      ('LE', 0)]
                wend = len(P)
                P += [('BZ', 0), ('LEA', 4), ('LI', 0), ('PSH', 0), ('LEA', -3), ('LI', 0), ('ADD', 0), ('PSH', 0),
                      ('LEA', -3), ('LI', 0), ('PSH', 0), ('IMM', S + 4), ('ADD', 0), ('LI', 0), ('SI', 0),
                      ('LEA', -3), ('PSH', 0), ('LI', 0), ('PSH', 0), ('IMM', 4), ('ADD', 0), ('SI', 0), ('JMP', wloop)]
                bloop = base + len(P)
                P[wend] = ('BZ', bloop)
                # while k < r: buf[k] = S[4 + k]; k += 1
                P += [('LEA', -3), ('LI', 0), ('PSH', 0), ('LEA', -2), ('LI', 0), ('LT', 0)]
                bend = len(P)
                P += [('BZ', 0), ('LEA', 4), ('LI', 0), ('PSH', 0), ('LEA', -3), ('LI', 0), ('ADD', 0), ('PSH', 0),
                      ('LEA', -3), ('LI', 0), ('PSH', 0), ('IMM', S + 4), ('ADD', 0), ('LC', 0), ('SC', 0),
                      ('LEA', -3), ('PSH', 0), ('LI', 0), ('PSH', 0), ('IMM', 1), ('ADD', 0), ('SI', 0), ('JMP', bloop)]
                after = base + len(P)
                P[bend] = ('BZ', after)
                # total += r; buf += r; n -= r; if r == CH and n > 0: loop
                P += [('LEA', -1), ('PSH', 0), ('LI', 0), ('PSH', 0), ('LEA', -2), ('LI', 0), ('ADD', 0), ('SI', 0),
                      ('LEA', 4), ('PSH', 0), ('LI', 0), ('PSH', 0), ('LEA', -2), ('LI', 0), ('ADD', 0), ('SI', 0),
                      ('LEA', 2), ('PSH', 0), ('LI', 0), ('PSH', 0), ('LEA', -2), ('LI', 0), ('SUB', 0), ('SI', 0),
                      ('PSH', 0), ('IMM', 0), ('GT', 0)]
                bz_more = len(P)
                P += [('BZ', 0), ('LEA', -2), ('LI', 0), ('PSH', 0), ('IMM', CH), ('EQ', 0), ('BNZ', loop)]
                done = base + len(P)
                P[bz_more] = ('BZ', done)
                P += [('LEA', -1), ('LI', 0), ('LEV', 0)]                        # return total
                ret_r = base + len(P)
                # r <= 0 on this request: return total if total > 0 else r
                P += [('LEA', -1), ('LI', 0), ('PSH', 0), ('IMM', 0), ('NE', 0)]
                P += [('BNZ', done), ('LEA', -2), ('LI', 0), ('LEV', 0)]
                P[bz_ok] = ('BNZ', ret_r)
                P[bz_ok2] = ('BNZ', ret_r)
                assert all(isinstance(x, tuple) for x in P)
                stub = [I(isa.BY_NAME[nm], v & M32) if nm != 'OPEN' else I(isa.OPEN, v) for nm, v in P]
            elif kind == K_FSTAT:
                # result; then *(int *)stbuf = size word (delivery row 4); stbuf = arg 1 (LEA 2 + 2*(argc-2))
                P = [('ENT', 0), ('OPEN', (kind << 8) | argc), ('LEA', 2 + 2 * (argc - 2)), ('LI', 0), ('PSH', 0),
                     ('IMM', S + 4), ('LI', 0), ('SI', 0), ('IMM', S), ('LI', 0), ('LEV', 0)]
                stub = [I(isa.BY_NAME[nm], v & M32) for nm, v in P]
            else:
                stub = [I(isa.ENT, 0), req, I(isa.IMM, S), I(isa.LI, 0), I(isa.LEV, 0)]
            code += stub
        code[idx] = I(isa.JSR, stubs[key])
        sites += 1
    return code, dict(sites=sites, stubs={f'{k[0]}:{k[1]}': v for k, v in stubs.items()}, image=n0, linked=len(code))


class LazyRef:
    """the reference token stream, generated on demand (tool mode, relative deliveries)."""

    def __init__(self, O, IO, code, host, max_steps):
        self.O, self.IO = O, IO
        self.m = O.Machine(code, 'tool', [], relative=True)
        self.host, self.buf, self.steps, self.done, self.max_steps = host, [], 0, False, max_steps
        self.requests = 0

    def _fill(self, upto):
        while not self.done and len(self.buf) < upto:
            if self.steps >= self.max_steps:
                self.done = True
                break
            st = self.m.step()
            self.steps += 1
            self.buf += self.O.frame_tokens(st)
            if st['halt']:
                self.buf.append(self.IO.EP.T_HALT)
                self.done = True
            elif st['event'] and st['event'][0] == 'request':
                ins = self.m.code[st['at']]
                self.m.deliver(self.host.handle(ins.op, ins.imm, self.m.sp, self.m.mem, bp=self.m.bp))
                self.requests += 1
                if self.requests == 1:
                    self.first_request_step = self.steps

    def __len__(self):
        self._fill(len(self.buf) + 1)
        return len(self.buf) if self.done else 1 << 62

    def __getitem__(self, i):
        self._fill(i + 1)
        return self.buf[i] if i < len(self.buf) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--image', default=str(Path.home() / 'c4_runs/v5c_input/doom_image.pkl'))
    ap.add_argument('--max-steps', type=int, default=200000)
    ap.add_argument('--page', type=int, default=32)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--log-every', type=int, default=2000)
    ap.add_argument('--checkpoint')
    ap.add_argument('--checkpoint-every', type=float, default=900.0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--rebase-above', type=int, default=0,
                    help='OPT-IN, pending owner ruling: host re-rotates cached keys (BoundedVM.rebase) when a frame ends above this position')
    ap.add_argument('--rebase-to', type=int, default=600000)
    ap.add_argument('--ref-only', action='store_true', help='run the reference alone (stdout, requests, steps)')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.environ['LLMVM_05B_NPZ'] = a.npz
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import io05b_oracle as O
    from c4_min import isa
    EP = IO.EP
    image = pickle.load(open(a.image, 'rb'))
    code, link = link_doom(image, isa, IO)
    files = {'./doom1.wad': WAD.read_bytes()}          # Doom probes ./<name>.wad (IdentifyVersion)
    ref = LazyRef(O, IO, code, DoomHost(files), a.max_steps)
    if a.ref_only:
        t0 = time.perf_counter()
        first_req = None
        while not ref.done:
            ref._fill(len(ref.buf) + 35 * 10000)
            if first_req is None and ref.requests:
                first_req = ref.steps
            ref.buf = ref.buf[-70:] if len(ref.buf) > 10 ** 6 else ref.buf     # keep memory flat
        mem = ref.m.mem
        nz = sum(1 for v in mem.values() if v)
        nzw = len({a_ & ~3 for a_, v in mem.items() if v})
        rep = dict(link=link, steps=ref.steps, halted=bool(ref.m.halted), requests=ref.requests,
                   memory_bytes_written=len(mem), nonzero_bytes=nz, nonzero_words=nzw,
                   first_request_step=getattr(ref, 'first_request_step', None), calls=ref.host.log[:40], ncalls=len(ref.host.log),
                   stdout=bytes(ref.host.stdout).decode('latin-1'), seconds=round(time.perf_counter() - t0, 1))
        print(json.dumps({k: v for k, v in rep.items() if k != 'calls'})[:3000], flush=True)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1))
        return
    meta = json.loads(open(a.npz + '.json').read())
    assert meta.get('io') == 'tool', 'needs the tool-mode build'
    if a.device.startswith('cuda'):
        while torch.cuda.mem_get_info(torch.device(a.device))[0] < 4 * 2 ** 30:
            time.sleep(30)
    vm = FQ.LeanVM(npz=a.npz, device=a.device)
    b = UB.BoundedVM(vm, EP, evict=True)
    b.rebase_above, b.rebase_to = a.rebase_above, a.rebase_to
    b.io = IO
    fr = meta.get('fetch_readout') or {}
    if isinstance(fr, str):
        import ast
        fr = ast.literal_eval(fr)
    b.readout_group = (int(fr.get('layer', 1)), int(fr.get('kv_group', 0)))
    b.paging = dict(page=a.page, prompt_code=a.page)
    b.relative = True
    b.keep_input_rows = True
    b.tool_runner = DoomHost(files)
    b.stop_on_diverge = True
    b.invariant_every = 16          # the eviction-invariant monitor runs every 16 frames (cost grows with live bytes)
    b.progress = True
    b.checkpoint, b.checkpoint_every = a.checkpoint, a.checkpoint_every
    prompt = IO.build_prompt_io(code[:a.page], [], v5=True)
    if a.checkpoint and os.path.exists(a.checkpoint):          # the reference is replayed to the resume point
        with open(a.checkpoint, 'rb') as f:
            n_out = len(pickle.load(f)['out'])
        ref._fill(n_out + 1)
    print(json.dumps(dict(link=link, prompt_tokens=len(prompt))), flush=True)
    t0 = time.perf_counter()
    got = b.run_spec(prompt, code, ref, 35 * a.max_steps, EP.T_HALT, log_every=a.log_every)
    dt = time.perf_counter() - t0
    ref._fill(len(got) + 1)
    exp = ref.buf
    bad = FQ.first_diff(got, exp[:len(got)])
    steps_exact = (bad if bad is not None else len(got)) // 35
    rep = dict(npz=a.npz, weights=vm.info['state_dict_sha256'], link=link, device=a.device,
               mode=('rebase: host re-rotates cached keys; pending owner ruling' if a.rebase_above else 'no rebase'),
               rebase_above=a.rebase_above, rebase_to=a.rebase_to, rebases=getattr(b, 'rebases', 0),
               base=getattr(b, 'base', 0), absolute_last_position=int(b.row_pos[-1]), emitted=len(got), exact_prefix=bad is None,
               first_bad=bad, got=None if bad is None or bad >= len(got) else got[bad], want=None if bad is None or bad >= len(exp) else exp[bad],
               steps_exact=steps_exact, reference_steps=ref.steps, requests=getattr(b, 'requests', 0),
               reference_requests=ref.requests, tool_calls_equal=b.tool_runner.log == ref.host.log[:len(b.tool_runner.log)],
               tool_log_tail=b.tool_runner.log[-5:], stdout=bytes(b.tool_runner.stdout).decode('latin-1'),
               page_loads=b.page_loads, last_position=int(b.row_pos[-1]) - getattr(b, 'base', 0), max_cached_rows=b.max_cached,
               live_bytes=len(b.latest), seconds=round(dt, 1), resumed_from=getattr(b, 'resumed_from', None),
               tok_s=round((len(got) - (getattr(b, 'resumed_from', 0) or 0)) / max(dt, 1e-9), 1))
    if bad is not None:
        f = bad // 35
        rep['first_bad_frame'] = dict(frame=f, offset=bad % 35, got=got[f * 35:f * 35 + 35], want=exp[f * 35:f * 35 + 35])
    print(json.dumps({k: v for k, v in rep.items() if k != 'first_bad_frame'}), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
