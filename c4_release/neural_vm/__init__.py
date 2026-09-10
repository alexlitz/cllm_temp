"""
Neural VM — shared ISA / oracle infrastructure (golden model REMOVED).

The corrector-heavy production c4-VM (the ``state_dict_sha256`` 174ece66 /
e50521f3 golden built by ``compile_full_vm_dynamic`` in
``unified_compiler/``) was surgically DELETED on branch ``golden-deleted``
(see ``docs/GOLDEN_DELETED.md``). It is recoverable from git history and from
the ``hf-release-consolidated`` branch.

What remains here is only the *shared, byte-exact-by-construction* infra that
the min-flop / fp32-limb VM (``c4_min/``, ``examples/``) and the C→c4
compilers (``src/compiler.py`` / ``src/compiler32.py``) depend on:

* :mod:`neural_vm.embedding` — the :class:`Opcode` enum (``c4_min/isa.py``
  mirrors its numeric values).
* :mod:`neural_vm.constants` — ``INSTR_WIDTH`` / ``PC_OFFSET`` etc. (imported
  by ``src/compiler32.py`` + ``src/compiler.py``).
* :mod:`neural_vm.verification.symbolic_program` —
  :class:`SymbolicDeclarativeProgramRunner`, the reference ISA oracle that
  ``c4_min`` verifies against.
* :mod:`neural_vm.nibble_bytecode_executor` — reference div/mod semantics
  (mirrored by ``c4_min/nibble_muldivmod.py``).

The golden runner / compiler symbols (``AutoregressiveVM``,
``AutoregressiveVMRunner``, ``PureFFN`` …) are no longer importable — those
modules are gone.
"""

from .embedding import E, Opcode

__all__ = [
    "E",
    "Opcode",
]
