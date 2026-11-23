"""harness.py — build the byte-cell machine on a translated (Doom-ABI) stream,
next to the independent plain-bytes reference used by the shim's gates."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DM = os.path.abspath(os.path.join(HERE, "..", "doom_minparam"))
sys.path.insert(0, DM)
sys.path.insert(0, HERE)

import run_machine_bc as BC  # noqa: E402  (shipped package path, Doom I/O, lockstep)
import bytecam  # noqa: E402              (FlatM3: the plain-bytes reference)
import bytecell  # noqa: E402

from c4vm_minflop import isa as CIS  # noqa: E402

MASK = 0xFFFFFFFF


def build_cell(tcode, data, audit=False, stack_base=BC.ORACLE_STACK):
    """(machine, reference): ByteAddrFp64VM + FlatM3 for translated ``tcode``.
    No shim: the machine's memory is ``bytecell.ByteRowMemory``."""
    instrs = [CIS.Instr(int(op), int(imm) & MASK) for op, imm in tcode]
    VM = bytecell.make_vm_class()
    vm = VM(instrs, B=1, device="cpu", mask=MASK, files={}, stdin_bytes=b"",
            neural_stdin=True, audit=audit)
    vm.mem.io_write_bytes(BC.DATA_BASE, bytes(data))
    old = vm.io
    new = BC.DoomIOBC.__new__(BC.DoomIOBC)
    new.__dict__.update(old.__dict__)
    new._doom_fds = {}
    new._next_fd = 3
    new._vm = vm
    vm.io = new
    BC._set_regs(vm, 0, 0, stack_base, stack_base)
    _S2, _F2, FlatM3 = bytecam.make_replicas()
    ref = FlatM3(tcode, bytes(data), stack_top=stack_base)
    return vm, ref
