"""Collect the wave-14 open-cell queue records (ids w14oc-*, author wave14-open-cells-cpu) and their result files.
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §11.

    python3 analysis/w14_open_cells/collect.py [--copy]

Prints one line per record: its state, or verdict + wall + finish time + the record's "detail" verbatim. Then the
per-item totals read from the result files of the finished jobs.

--copy also copies the result files from the frozen queue worktree into this directory, writes queue_records.json
(the done records verbatim) and one results file per task item under results/:
  a_bundlers_whole_corpus.json   (a) bundler gates, fp64 + fp32, whole test_suite_1000 in 8 shards each: every shard
                                     with its verbatim PROOF_RESULT line, every program with its gate row
  b_bundle_refvm_mixed.json      (b) a bundle on the reference c4 VM, mixed F, program 100000
  c_runtime_refvm_sample.json    (c) the C4-C runtime's bytecode on the reference c4 VM, fp64 / fp32 / mixed, stated
                                     sample; the earlier program-100000 record of each network is listed for context

Counting rules. A job counts only on a done record with verdict PROVEN. The bundler gate rewrites its result file
after every program, so a result file without a done record is a checkpoint of a running job: it is reported as
running and not counted. The verbatim PROOF_RESULT line of a job is "PROOF_RESULT: <verdict> <detail>".
"""
import glob
import json
import os
import shutil
import sys
import time

Q = os.path.expanduser("~/c4_runs/proof_queue")
QOUT = "/home/alexlitz/c4_wt/w14-open-cells-q/c4_release/analysis/w14_open_cells"
HERE = os.path.dirname(os.path.abspath(__file__))
AUTHOR = "wave14-open-cells-cpu"
KINDS = ("fp64", "fp32")
SHARDS = 8
PROGRAMS = 1096
# the sample of the C4-C runtime on the reference c4 VM (c); mixed 100000 ran in wave 8 (w8mx-c4onnx-refvm-100000)
SAMPLE = {"fp64": [100000, 100100, 100150, 100200, 101026],
          "mixed": [100100, 100150, 100200, 101026],
          "fp32": [100100, 100150, 100200, 101026]}
TAG = {"fp64": "fp64", "fp32": "fp32", "mixed": "mixed"}
# earlier records, kept for context in (c): program 100000 of each network
PRIOR = ["hp-bundle-refvm-fp64-100000", "obq-c4onnx-refvm-fp32-100000", "w8mx-c4onnx-refvm-100000",
         "w8-c4onnx05b-refvm-c0-r2"]
NET = {"fp64": "fp64 Doom-variant frame network cc937c27", "fp32": "fp32 Doom-variant frame network 8b5d4fe1",
       "mixed": "mixed-plan Doom-variant frame network 1b63ba67 (FLOAT + DOUBLE tensors)"}


def load(d, jid):
    f = f"{Q}/{d}/{jid}.json"
    return json.load(open(f)) if os.path.exists(f) else None


def records():
    recs = {}
    for d in ("pending", "running", "done"):
        for f in sorted(glob.glob(f"{Q}/{d}/w14oc-*.json")):
            j = json.load(open(f))
            if j.get("author") != AUTHOR:          # another wave-14 task shares the id prefix
                continue
            j["_state"] = d
            recs[j["id"]] = j
    return recs


def line(j):
    """the verbatim PROOF_RESULT line of a done record"""
    return f"PROOF_RESULT: {j['verdict']} {j['detail']}"


def show(j):
    if j["_state"] == "done":
        return (f"{j['id']}: {j['verdict']} {j['wall_s']} s, finished {j['finished']}: {line(j)}")
    return f"{j['id']}: {j['_state']}"


def strip(j):
    return {k: v for k, v in j.items() if not k.startswith("_")}


def bundler_shard(kind, i):
    return f"w14oc-bundlers-{kind}-all-{i}of{SHARDS}"


def result_file(name):
    f = f"{QOUT}/{name}"
    return json.load(open(f)) if os.path.exists(f) else None


def counts(rows):
    t = dict(programs=0, listing_equals_compiler32=0, c4_bundler_identical=0, tokens_equal_reference=0,
             exit_equal_reference=0, passed=0, failed=0, skipped=0, tokens=0)
    for row in rows.values():
        t["programs"] += 1
        t["listing_equals_compiler32"] += bool(row.get("listing_equals_compiler32"))
        if row["verdict"] != "pass":
            t["skipped" if row["verdict"].startswith("skipped") else "failed"] += 1
            continue
        t["c4_bundler_identical"] += bool(row["c4_bundler_identical"])
        t["tokens_equal_reference"] += bool(row["tokens_equal_reference"])
        t["exit_equal_reference"] += bool(row["exit_equal_reference"])
        t["passed"] += 1
        t["tokens"] += row["tokens"]
    return t


def item_a(recs):
    out = dict(item="(a) bundler gates (bundler.py + C4-C c4bundler.c) over the whole test_suite_1000, fp64 + fp32",
               what_one_program_checks=("the system_prompt.c (gcc -m32) listing == compiler32's words and data "
                                        "(listing_equals_compiler32); the C4-C bundler's output == the Python bundler's, "
                                        "byte for byte (c4_bundler_identical); the bundle (one C file: runtime + .onnx + "
                                        "bytecode, gcc -m32) emits tokens == the reference stream and exits with the "
                                        "reference exit mod 256 (tokens_equal_reference, exit_equal_reference). verdict "
                                        "== 'pass' is the last three; the listing comparison is counted on its own"),
               note_verdict_line=("the shard's PROOF_RESULT line counts pass / (pass + fail); skipped programs "
                                  "(non-empty data segment) are not in that ratio and are 0 here"),
               networks={})
    for kind in KINDS:
        net = dict(network=NET[kind], shards=[], programs={}, totals=None, whole_corpus=None)
        pids = set()
        fps = set()
        for i in range(SHARDS):
            jid = bundler_shard(kind, i)
            j = recs.get(jid)
            r = result_file(f"bundle_{kind}_all_{i}of{SHARDS}.json")
            s = dict(shard=f"{i}of{SHARDS}", id=jid, programs="test_suite_1000 index = i mod 8, every program (137)",
                     state=j["_state"] if j else "not submitted")
            if j and j["_state"] == "done":
                s.update(verdict=j["verdict"], wall_s=j["wall_s"], finished=j["finished"], line=line(j), log=j["log"],
                         timeout_s=j["timeout_s"], cmd=j["cmd"])
            if r is not None:
                s["programs_in_result_file"] = len(r["rows"])
                s["fingerprint"] = r["fingerprint"]
                s["onnx_bytes"] = r["onnx_bytes"]
            s["counted"] = bool(j and j["_state"] == "done" and j["verdict"] == "PROVEN" and r is not None)
            if s["counted"]:
                fps.add(r["fingerprint"])
                for pid, row in r["rows"].items():
                    assert pid not in pids, pid
                    pids.add(pid)
                    net["programs"][pid] = dict(shard=f"{i}of{SHARDS}", record=jid, **row)
            elif r is not None:
                s["checkpoint_note"] = (f"result file holds {len(r['rows'])} programs; job not done, not counted")
            net["shards"].append(s)
        n_done = sum(s["counted"] for s in net["shards"])
        net["totals"] = dict(shards_proven=n_done, shards_total=SHARDS, fingerprints=sorted(fps),
                             **counts(net["programs"]))
        complete = (n_done == SHARDS and len(pids) == PROGRAMS and net["totals"]["passed"] == PROGRAMS
                    and len(fps) == 1)
        net["whole_corpus"] = dict(
            complete=complete,
            statement=(f"{net['totals']['passed']}/{net['totals']['programs']} programs passed of "
                       f"{net['totals']['programs']} run in {n_done}/{SHARDS} PROVEN shards"
                       + (f" = the whole corpus ({PROGRAMS})" if complete else
                          f"; the whole corpus is {PROGRAMS}, so "
                          + ("not yet complete" if n_done < SHARDS else "NOT a whole-corpus pass"))))
        out["networks"][kind] = net
    return out


def refvm_report(jid, tag, pid, bundle=False):
    name = f"bundle_refvm_{tag}_{pid}.json" if bundle else f"refvm_{tag}_{pid}.json"
    r = result_file(name)
    if r is None:
        return None
    keep = ("bundle", "kind", "variant", "fingerprint", "pid", "emitted_requested", "ref_vm", "end", "onnx_bytes",
            "refvm_stdout_equals_native", "tokens_equal_reference", "refvm_stdout_tail")
    return dict(result_file=name, **{k: r[k] for k in keep if k in r}, n_refvm_tokens=len(r.get("refvm_tokens", [])))


def item_b(recs):
    jid = "w14oc-bundle-refvm-mixed-100000"
    j = recs.get(jid)
    out = dict(item="(b) a bundle on the reference c4 VM, mixed F (kind mixed-plan), program 100000",
               what_it_checks=("bundler.py's bundle (ONE C file: C4-C ONNX runtime + the mixed-plan step graph + "
                               "program 100000's bytecode; payload in a string literal, no stdin) compiled by compiler32 "
                               "(api.compile_c) and run as bytecode on the package reference c4 VM with the opt-in "
                               "above_data loader layout (stdlib __heap_ptr set by the loader; no wrapper, no preset): "
                               "every emitted token == the reference stream incl. HALT, and the VM's stdout == the "
                               "native gcc -m32 build's stdout"),
               note_verdict_line="the record's detail reads 'None VM steps': the tool asks ref_trace_compiler_abi "
                                 "for a step count, which that function does not return (abi.py:274); the wall time is "
                                 "the measure recorded",
               id=jid, state=j["_state"] if j else "not submitted")
    if j and j["_state"] == "done":
        out.update(verdict=j["verdict"], wall_s=j["wall_s"], finished=j["finished"], line=line(j), log=j["log"],
                   timeout_s=j["timeout_s"], cmd=j["cmd"])
    out["report"] = refvm_report(jid, "mixed", 100000, bundle=True)
    return out


def item_c(recs):
    out = dict(item="(c) the C4-C ONNX runtime (softfloat.c + exp64.c + c4onnx.c) as bytecode on the reference c4 VM, "
                    "fp64 / fp32 / mixed, a stated sample",
               what_it_checks=("the runtime's C4 C compiled by compiler32 (api.compile_c, default loader) and run as "
                               "bytecode on the package reference c4 VM, stdin = the network's step graph + the program's "
                               "bytecode, row selection; every emitted token == the reference stream incl. HALT, and the "
                               "VM's stdout == the native gcc build's stdout (exit code included)"),
               note_verdict_line="same 'None VM steps' note as (b); one queue job per program; the native gcc build of "
                                 "the same runtime passed the whole corpus 1,096/1,096 on each network earlier (matrix "
                                 "§1 row 7)",
               networks={})
    for kind in ("fp64", "fp32", "mixed"):
        net = dict(network=NET[kind], sample=SAMPLE[kind], programs=[])
        for pid in SAMPLE[kind]:
            jid = f"w14oc-c4onnx-refvm-{TAG[kind]}-{pid}"
            j = recs.get(jid)
            p = dict(id=jid, pid=pid, state=j["_state"] if j else "not submitted")
            if j and j["_state"] == "done":
                p.update(verdict=j["verdict"], wall_s=j["wall_s"], finished=j["finished"], line=line(j),
                         log=j["log"], timeout_s=j["timeout_s"])
            rep = refvm_report(jid, TAG[kind], pid)
            if rep is not None:
                p.update(report=rep["result_file"], emitted_tokens=rep["n_refvm_tokens"],
                         tokens_equal_reference=rep["tokens_equal_reference"],
                         stdout_equals_native=rep["refvm_stdout_equals_native"], exit=rep["ref_vm"]["exit"],
                         vm_s=rep["ref_vm"]["s"], fingerprint=rep["fingerprint"], end=rep["end"])
            net["programs"].append(p)
        done = [p for p in net["programs"] if p.get("verdict")]
        net["totals"] = dict(sample=len(net["programs"]), run=len(done),
                             proven=sum(p["verdict"] == "PROVEN" for p in done),
                             other=sorted({p["verdict"] for p in done if p["verdict"] != "PROVEN"}),
                             not_run=[p["id"] for p in net["programs"] if not p.get("verdict")])
        out["networks"][kind] = net
    out["program_desc"] = {}
    a = item_a(recs)          # the descriptions of the sample programs, from the bundler rows when they exist
    for kind in KINDS:
        for pid, row in a["networks"][kind]["programs"].items():
            out["program_desc"].setdefault(pid, row["desc"])
    out["prior_records_program_100000"] = {}
    for jid in PRIOR:
        j = load("done", jid)
        out["prior_records_program_100000"][jid] = (
            dict(verdict=j["verdict"], wall_s=j["wall_s"], finished=j["finished"], line=line(j)) if j else "no record")
    return out


def write(path, obj, indent=None):
    """compact JSON by default (the per-program rows of (a) are long); indent=1 for the small files"""
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, sort_keys=False, separators=(",", ": ") if indent else (",", ":"))
        f.write("\n")


def main():
    copy = "--copy" in sys.argv
    recs = records()
    for jid, j in sorted(recs.items()):
        print(show(j))
    a, b, c = item_a(recs), item_b(recs), item_c(recs)
    for kind in KINDS:
        t = a["networks"][kind]["totals"]
        print(f"(a) {kind}: shards PROVEN {t['shards_proven']}/{t['shards_total']}, fingerprints {t['fingerprints']}: "
              f"programs {t['programs']}, pass {t['passed']}, fail {t['failed']}, skipped {t['skipped']}; listing == "
              f"compiler32 {t['listing_equals_compiler32']}, C4-C bundler == Python bundler "
              f"{t['c4_bundler_identical']}, tokens == reference {t['tokens_equal_reference']}, exit == reference "
              f"{t['exit_equal_reference']}, tokens {t['tokens']} -> {a['networks'][kind]['whole_corpus']['statement']}")
    print(f"(b) mixed bundle on the reference VM: {b['state']}" + (f" {b['verdict']} {b['wall_s']} s: {b['line']}"
                                                             if b.get("verdict") else ""))
    for kind, net in c["networks"].items():
        t = net["totals"]
        print(f"(c) {kind}: sample {t['sample']}, run {t['run']}, PROVEN {t['proven']}, other {sorted(t['other'])}")
    if not copy:
        return
    for f in glob.glob(f"{QOUT}/*.json"):
        shutil.copy(f, HERE)
    os.makedirs(f"{HERE}/results", exist_ok=True)
    write(f"{HERE}/queue_records.json",
          {k: strip(v) for k, v in sorted(recs.items()) if v["_state"] == "done"})
    for name, obj in (("a_bundlers_whole_corpus", a), ("b_bundle_refvm_mixed", b), ("c_runtime_refvm_sample", c)):
        obj = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), queue_snapshot=dict(
            pending=[k for k, v in recs.items() if v["_state"] == "pending"],
            running=[k for k, v in recs.items() if v["_state"] == "running"],
            done=[k for k, v in recs.items() if v["_state"] == "done"]), **obj)
        write(f"{HERE}/results/{name}.json", obj, indent=None if name.startswith("a_") else 1)
        print("wrote", f"results/{name}.json")


if __name__ == "__main__":
    main()
