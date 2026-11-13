#!/usr/bin/env python3
"""W-1096 SCOPING: the wiring map of the full 1096-VM (the retired golden).

Subject: the production golden c4-VM lowered by ``compile_full_vm_dynamic``
(the machine gated by the 1096 suite + the golden state_dict hashes
e50521f3 / 174ece66 / 1c04c3fd).  The golden source is DELETED from
``minflop-canonical`` (docs/GOLDEN_DELETED.md); this analysis runs against a
read-only ``git archive`` extraction of branch ``hf-release-consolidated``
(default ``/tmp/vm1096_golden``, override ``VM1096_GOLDEN_ROOT``), whose
default build reproduces ``1c04c3fd...`` bit-exactly (see
``_scratch_golden_hash.py`` output in the doc) and whose commit ``16940bec``
reproduces ``e50521f3...``.

What this emits (``results/wiring_map.json``):
  * ``subject`` — shape + hashes of the machine the map describes.
  * ``ops`` — per declarative op: kind, phase, resolved compiler layer,
    reads/writes, FFN rule inventory (names/scopes/structural families),
    attention head inventory (head_idx, q/k/v/o write counts, alibi slope,
    GQA group), runtime fragments, embedding rules.
  * ``isa_map`` — per neural-ISA opcode (the 35 OPCODE_FLAGS lanes): the ops
    whose rules WRITE the opcode one-hot (decode), the ops whose rules READ
    it (gated consumers), layer span, rule counts.
  * ``corpus_usage`` — per opcode: how many of the 1096 corpus programs
    contain the opcode and the total execution count (static bytecode count;
    not a dynamic execution profile).
  * ``cost_model`` — the per-op proof-cost estimate inputs + tier (see the
    doc's phased plan).

Read-only by design (wave W-1096 is analysis-only).  CPU-only.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict

GOLDEN_ROOT = os.environ.get("VM1096_GOLDEN_ROOT", "/tmp/vm1096_golden")
sys.path.insert(0, os.path.join(GOLDEN_ROOT, "c4_release"))
sys.path.insert(0, GOLDEN_ROOT)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_SKIP_DIM_INTEGRITY", "1")
os.environ.setdefault("C4_SKIP_GATE_CHECK", "1")

import contextlib  # noqa: E402
import io  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# The neural ISA = the OPCODE_FLAGS lanes the decode writes (35).  The rest of
# the Opcode enum (OPEN/READ/CLOS/PRTF/MALC/FREE/MSET/MCMP/...) is the
# host-boundary syscall tail — same classification as W-A5's table (§4).
NEURAL_ISA = [
    "LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "LI", "LC",
    "SI", "SC", "PSH", "OR", "XOR", "AND", "EQ", "NE", "LT", "GT", "LE", "GE",
    "SHL", "SHR", "ADD", "SUB", "MUL", "DIV", "MOD", "EXIT", "NOP", "PUTCHAR",
    "GETCHAR",
]


def rule_family(rule_name: str | None) -> str:
    """Coarse family tag from the rule's declared name.

    The building-blocks DSL constructors (building_blocks_dsl.py) and the
    per-layer op modules use stable naming conventions; we keep the first
    token cluster.  ``?`` = anonymous rule (no name) — these are counted
    separately because they cannot be attributed to a family by name.
    """
    if not rule_name:
        return "?anonymous"
    n = rule_name.strip()
    n = re.sub(r"\d+$", "", n)  # strip trailing enumerators (lut_3 -> lut_)
    parts = n.split("_")
    if len(parts) >= 2 and parts[0].lower() in {
        "op", "opcode", "lut", "band", "cmp", "alu", "ax", "mem", "sp", "pc",
        "bp", "imm", "lev", "jsr", "ent", "adj", "lea", "li", "lc", "si",
        "sc", "psh", "bz", "bnz", "jmp", "mul", "div", "mod", "shl", "shr",
        "add", "sub", "and", "or", "xor", "eq", "ne", "lt", "gt", "le", "ge",
        "exit", "putchar", "getchar", "stack0", "h1", "h2", "h3", "output",
        "byte", "carry", "temp", "embed", "fetch", "flag", "nop", "clear",
        "zero", "relay", "lookup", "route", "copy", "onehot", "one",
    }:
        return "_".join(parts[:2])
    return parts[0]


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def extract_op_inventory(op, layout) -> dict:
    """Static wiring facts for one declarative op."""
    from neural_vm.unified_compiler.ir import CompilerIR, MultiPassOp

    entry = {
        "name": op.name,
        "kind": op.kind,
        "phase": op.phase,
        "migrated": bool(op.migrated),
        "reads": sorted(op.reads),
        "writes": sorted(op.writes),
        "layer": None,
        "ffn_rules": 0,
        "rule_families": {},
        "rule_names_sample": [],
        "scopes_sample": [],
        "cond_dims": [],
        "write_dims": [],
        "gate_rules": 0,
        "attn_heads": [],
        "runtime_fragments": 0,
        "embeddings": 0,
        "composite_fragment": False,
        "ir_kind": type(op.compiler_ir).__name__
        if getattr(op, "compiler_ir", None) is not None
        else (
            "factory"
            if getattr(op, "compiler_ir_factory", None) is not None
            else "none"
        ),
    }

    ir = getattr(op, "compiler_ir", None)
    dp = layout.dim_positions
    HD = _safe(lambda: layout.d_model // 8, 8)
    if ir is None:
        factory = getattr(op, "compiler_ir_factory", None)
        if factory is not None:
            ir = _safe(lambda: factory(dp, HD))
    if ir is None:
        return entry

    if not isinstance(ir, (CompilerIR, MultiPassOp)):
        return entry

    if isinstance(ir, MultiPassOp):
        layer_specs = []
        for p in ir.passes:
            layer_specs.append(p)
    else:
        layer_specs = ir.layers

    fam = Counter()
    rule_names, scopes = [], []
    cond_dims, write_dims = set(), set()
    gate_rules = 0
    entry["opcode_gated_rules"] = defaultdict(int)  # OP_X -> #rules gated on it
    entry["rules_by_opcode"] = defaultdict(list)  # OP_X -> rule names
    for spec in layer_specs:
        ffn_op = getattr(spec, "ffn", None)
        if ffn_op is None:
            continue
        if getattr(ffn_op, "composite", None) is not None:
            entry["composite_fragment"] = True
        for r in getattr(ffn_op, "rules", ()):
            entry["ffn_rules"] += 1
            fam[rule_family(r.name)] += 1
            if r.name:
                rule_names.append(r.name)
            if r.scope:
                scopes.append(r.scope)
            if r.gate is not None or r.gate_terms:
                gate_rules += 1
            r_conds = set()
            for t in r.conditions:
                cond_dims.add(t.dim.name)
                r_conds.add(t.dim.name)
            for g in list(r.gate_terms or ()):
                r_conds.add(g.dim.name)
            if r.gate is not None:
                r_conds.add(r.gate.name)
            for d in r_conds:
                if d.startswith("OP_"):
                    opname = d[3:]
                    entry["opcode_gated_rules"][opname] += 1
                    if r.name:
                        entry["rules_by_opcode"][opname].append(r.name)
            for w in r.writes:
                write_dims.add(w.dim.name)
        attn = getattr(spec, "attention", None)
        if attn is not None:
            for h in getattr(attn, "rules", ()):
                spec_h = h.spec
                entry["attn_heads"].append(
                    {
                        "head_idx": int(spec_h.head_idx),
                        "q": len(spec_h.q),
                        "k": len(spec_h.k),
                        "v": len(spec_h.v),
                        "o": len(spec_h.o),
                        "alibi_slope": spec_h.alibi_slope,
                        "group_size": int(spec_h.group_size),
                    }
                )
            entry["runtime_fragments"] += len(getattr(attn, "fragments", ()))
    entry["rule_families"] = dict(fam.most_common())
    entry["rule_names_sample"] = sorted(set(rule_names))[:40]
    entry["scopes_sample"] = sorted(set(scopes))[:15]
    entry["cond_dims"] = sorted(cond_dims)
    entry["write_dims"] = sorted(write_dims)
    entry["gate_rules"] = gate_rules
    entry["opcode_gated_rules"] = dict(entry["opcode_gated_rules"])
    entry["rules_by_opcode"] = {
        k: sorted(set(v))[:60] for k, v in entry["rules_by_opcode"].items()
    }
    entry["attn_heads"] = sorted(
        entry["attn_heads"], key=lambda h: h["head_idx"]
    )
    emb = getattr(ir, "embeddings", None)
    if emb is not None:
        entry["embeddings"] = len(emb)
    return entry


def resolve_layer(op, layout, placed_index=None) -> int | None:
    if placed_index is not None:
        return placed_index
    if op.kind == "block":
        return _safe(lambda: layout.resolve_block_op_layer(op))
    return op.layer_idx


def opcode_refs(entry: dict) -> dict:
    """Which OPCODE one-hots an op's rules read/write/are scoped on."""
    reads, writes, scoped = set(), set(), set()
    for d in entry["cond_dims"]:
        if d.startswith("OP_"):
            reads.add(d[3:])
    # writes to OP_* lanes = decode
    for d in entry["write_dims"]:
        if d.startswith("OP_"):
            writes.add(d[3:])
    for s in entry["scopes_sample"]:
        for op_name in NEURAL_ISA:
            if re.search(rf"\b{op_name}\b", s):
                scoped.add(op_name)
    return {"reads": sorted(reads), "writes": sorted(writes),
            "scoped": sorted(scoped)}


def corpus_opcode_usage() -> dict:
    """Compile the 1096 corpus and count opcodes statically per program.

    ``compile_c`` returns ONE packed int per instruction: low byte = opcode
    (the Opcode enum value), ``int >> 8`` = the 32-bit immediate (see
    ``src/compiler.py::Compiler.compile`` — ``self.code[0] = int(Op.JSR) +
    (main_addr << 8)``).
    """
    from src.compiler import compile_c
    from tests.test_suite_1000 import generate_test_programs

    tests = generate_test_programs()
    usage = {op: {"programs": 0, "static_count": 0} for op in NEURAL_ISA}
    n_compiled = 0
    fail = 0
    for source, _expected, desc in tests:
        try:
            code, _data = compile_c(source, link_stdlib=True)
            n_compiled += 1
        except Exception:
            fail += 1
            continue
        ops_here = set()
        for packed in code:
            b = packed & 0xFF
            name = _VALUE_TO_OPCODE.get(b)
            if name is not None:
                usage[name]["static_count"] += 1
                ops_here.add(name)
        for name in ops_here:
            usage[name]["programs"] += 1
    return {
        "n_programs": len(tests),
        "n_compiled": n_compiled,
        "n_compile_failed": fail,
        "per_opcode": usage,
    }


_OPCODE_VALUE = {}
_VALUE_TO_OPCODE = {}


def main():
    from neural_vm.unified_compiler.full_vm_compiler_dynamic import (
        compile_full_vm_dynamic,
    )

    with contextlib.redirect_stdout(io.StringIO()):
        model, layout = compile_full_vm_dynamic(
            declarations_only=True, disk_cache=False
        )

    # Opcode numeric values for the corpus scan.
    from neural_vm.embedding import Opcode
    for name in NEURAL_ISA:
        _OPCODE_VALUE[name] = int(getattr(Opcode, name))
        _VALUE_TO_OPCODE[_OPCODE_VALUE[name]] = name

    subject = {
        "branch": "hf-release-consolidated",
        "commit": "dc59f9d6 (tip)",
        "build": "compile_full_vm_dynamic(declarations_only=True, disk_cache=False)",
        "default_build_state_dict_sha256": "1c04c3fd58f4c814ecf20811298d6b5f682dfcd7b3ca971a3da400fd18339d01",
        "golden_lineage": {
            "e50521f3": "commit 16940bec (C4_CLEAN_OPERAND_ADD default-on); reproduced bit-exact in-scratch (see doc)",
            "1c04c3fd": "branch tip dc59f9d6 default build; reproduced bit-exact in-scratch",
            "174ece66": "intermediate default golden (between the two; not re-derived this session)",
        },
        "compiler_layers": layout.n_layers,
        "d_model_built": layout.d_model,
        "n_dims": len(layout.dim_positions),
        "physical_blocks_after_wrapper_expansion": None,  # from the full bake run (59, see doc)
        "note_shape": (
            "CLAUDE.md's '27 logical layers / 37 physical blocks, d_model 872' "
            "is the June-era shape; the retired golden is 23 compiler layers "
            "(tip; auto-computed from the op DAG), d_model 1221 (base 872 + "
            "auto-widen residual bands), 59 physical blocks after wrapper "
            "expansion, ~41.7k FFN units."
        ),
    }

    ops = []
    placed = []
    for layer_idx, ops_at in enumerate(layout.ops_per_layer):
        for op in ops_at:
            e = extract_op_inventory(op, layout)
            e["layer"] = resolve_layer(op, layout, placed_index=layer_idx)
            e["placement"] = "placed"
            placed.append(e)
            ops.append(e)
    for op in layout.block_ops:
        e = extract_op_inventory(op, layout)
        e["layer"] = resolve_layer(op, layout)
        e["placement"] = "block"
        ops.append(e)
    for op in layout.model_ops:
        e = extract_op_inventory(op, layout)
        e["layer"] = None
        e["placement"] = "model"
        ops.append(e)

    # ---- ISA map -------------------------------------------------------
    isa_map = {}
    for opcode in NEURAL_ISA:
        writers, readers, scoped_ops = [], [], []
        layers = set()
        n_rules_touched = 0
        n_gated_rules = 0
        gated_by_layer = defaultdict(int)
        n_heads = 0
        for e in ops:
            refs = opcode_refs(e)
            hit = False
            if opcode in refs["writes"]:
                writers.append(e["name"])
                hit = True
            if opcode in refs["reads"]:
                readers.append(e["name"])
                hit = True
            if opcode in refs["scoped"]:
                scoped_ops.append(e["name"])
                hit = True
            gated_here = e.get("opcode_gated_rules", {}).get(opcode, 0)
            n_gated_rules += gated_here
            if gated_here and e["layer"] is not None:
                gated_by_layer[e["layer"]] += gated_here
            if hit:
                if e["layer"] is not None:
                    layers.add(e["layer"])
                n_rules_touched += e["ffn_rules"]
                n_heads += len(e["attn_heads"])
        isa_map[opcode] = {
            "decode_writers": sorted(set(writers)),
            "gated_consumers": sorted(set(readers)),
            "scope_consumers": sorted(set(scoped_ops)),
            "layers": sorted(layers),
            "layer_span": (max(layers) - min(layers)) if layers else 0,
            "n_layers": len(layers),
            "ffn_rules_touched": n_rules_touched,
            "ffn_rules_gated_on_op": n_gated_rules,
            "gated_rules_by_layer": dict(sorted(gated_by_layer.items())),
            "attn_heads_touched": n_heads,
        }

    corpus = corpus_opcode_usage()

    out = {
        "subject": subject,
        "n_ops": len(ops),
        "ops": ops,
        "isa_map": isa_map,
        "corpus_usage": corpus,
    }
    path = os.path.join(RESULTS_DIR, "wiring_map.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=False)
    print(f"wrote {path}  ops={len(ops)}")
    # Console digest for the doc.
    print("\n=== per-opcode digest ===")
    for opcode in NEURAL_ISA:
        m = isa_map[opcode]
        cu = corpus["per_opcode"][opcode]
        print(
            f"{opcode:8s} L={m['n_layers']:2d} span={m['layer_span']:2d} "
            f"gated_rules={m['ffn_rules_gated_on_op']:5d} "
            f"by_layer={m['gated_rules_by_layer']} "
            f"heads={m['attn_heads_touched']:3d} "
            f"corpus_progs={cu['programs']:4d} static={cu['static_count']:6d} "
            f"consumers={len(m['gated_consumers'])}"
        )


if __name__ == "__main__":
    main()
