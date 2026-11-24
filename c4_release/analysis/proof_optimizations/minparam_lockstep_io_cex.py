"""Counterexample: lock-step lane batching of the SHIPPED min-param step() is not equal to
independent per-lane runs when a lane executes an I/O syscall.

`FullISACleverVM.step` (shipped vm_fullisa.py, inherited by Fp64WholeFullISAVM and mirrored by the
fp32 machine) decides "is this an I/O op?" from LANE 0 ONLY (`op_f[0]`), runs lane 0's syscall, and
commits its result to EVERY lane (`self.AX = z(new_ax)`, `self.SP = z(sp)`, `self.PC = self.PC + 1`).
So with B > 1 lanes in different states:
  * when lane 0 is at an I/O op, every other lane skips its own instruction and receives lane 0's
    AX and SP;
  * when another lane is at an I/O op and lane 0 is not, that lane's syscall runs as the datapath's
    no-op candidate (no output, AX unchanged).

Run: lane 0 boots the program; lane 1 is seeded with the state of the SAME program after k serial
steps (registers + its own memory dict, exactly as the checkpoint harness seeds lanes).  Both lanes
are stepped together and compared per step with the serial B=1 trace (lane 0 at t, lane 1 at t+k).
Prints PROOF_RESULT: REFUTED <first divergence> if lane batching differs from the serial runs.
Package: hf_release/c4-vm-minflop (fp64).  The fp32 package's step has the same lane-0 intercept
(checked textually below)."""
from __future__ import annotations
import copy, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'hf_release/c4-vm-minflop'))
import torch  # noqa: E402
from c4vm_minflop import api, abi  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM  # noqa: E402

SRC = r'''
int main() {
  int i; int s;
  i = 0; s = 0;
  while (i < 3) { printf("%d\n", i); s = s + i * 7; i = i + 1; }
  return s;
}
'''


def regs(vm, b):
    return tuple(int(x[b].round().item()) & 0xFFFFFFFF for x in (vm.PC, vm.SP, vm.BP, vm.AX))


def new_vm(code, mem_init, B):
    vm = Fp64WholeFullISAVM(code, B=B, device='cpu', mask=abi._MASK32, files={}, stdin_bytes=b'',
                            mem_init=mem_init)
    abi._install_compiler_abi(vm)
    z = lambda v: torch.full((B,), float(v), dtype=vm.dtype, device=vm.device)  # noqa: E731
    vm.PC = z(0); vm.SP = z(abi.STACK_TOP); vm.BP = z(abi.STACK_TOP); vm.AX = z(0)   # as api.run_c
    return vm


def drive(vm):
    vm.io._cur_sp = int(vm.SP[0].round().item())      # the shipped driver line (api.run_c)
    vm.step()


def main():
    torch.set_num_threads(1)
    code, mem_init = api.compile_c(SRC)
    # serial reference: the shipped machine, B=1
    ser = new_vm(code, mem_init, 1)
    trace, mems = [regs(ser, 0)], [copy.deepcopy(ser.mem._map[0])]
    while not bool(ser.halted[0]) and len(trace) < 5000:
        drive(ser)
        trace.append(regs(ser, 0)); mems.append(copy.deepcopy(ser.mem._map[0]))
    k = int(sys.argv[sys.argv.index('--k') + 1]) if '--k' in sys.argv else 1
    vm = new_vm(code, mem_init, 2)
    st = trace[k]
    for name, i in (('PC', 0), ('SP', 1), ('BP', 2), ('AX', 3)):
        t = getattr(vm, name).clone(); t[1] = float(st[i]); setattr(vm, name, t)
    vm.mem._map[1] = copy.deepcopy(mems[k]); vm.mem._dirty[1] = True
    first = None
    for t in range(len(trace) - 1 - k):
        op0 = code[trace[t][0]].op if trace[t][0] < len(code) else None
        op1 = code[trace[t + k][0]].op if trace[t + k][0] < len(code) else None
        drive(vm)
        got = (regs(vm, 0), regs(vm, 1))
        want = (trace[t + 1], trace[t + 1 + k])
        if got != want:
            first = dict(step=t, lane0_op=str(op0), lane1_op=str(op1),
                         lane0=dict(batched=got[0], serial=want[0]), lane1=dict(batched=got[1], serial=want[1]))
            break
    # textual check of the same lane-0 intercept in the fp32 package
    fp32 = REPO.parent / 'pkg-fp32/hf_release/c4-vm-minflop-fp32/c4vm_minflop_fp32/fp32_limb.py'
    fp32_txt = fp32.read_text() if fp32.exists() else ''
    fp32_lane0 = bool(re.search(r'op_f\[0\]|\[0\]\.round\(\)\.item\(\)\)\s*\n.*IO_SYSCALL', fp32_txt)) or 'IO_SYSCALL_OPS' in fp32_txt
    res = dict(program=SRC, k=k, serial_steps=len(trace) - 1, first_divergence=first, fp32_has_io_intercept=fp32_lane0)
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/minparam_lockstep_io_cex.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str)[:1500])
    if first:
        print(f"PROOF_RESULT: REFUTED lock-step lanes != independent runs (fp64 shipped step, B=2, lane 1 seeded "
              f"{k} steps ahead): at batched step {first['step']} lane ops ({first['lane0_op']}, {first['lane1_op']}): "
              f"lane0 {first['lane0']}, lane1 {first['lane1']}")
        sys.exit(1)
    print('PROOF_RESULT: INCONCLUSIVE no divergence on this program')
    sys.exit(2)


if __name__ == '__main__':
    main()
