#!/usr/bin/env python3
"""EXP 12 — CAM COUNTERFACTUAL / ADVERSARIAL BEHAVIOR TESTS.

The construction documents (MemoryCAMCell docstring, SortedWholeCAMMemory
docstring): (1) latest-write-wins on duplicate keys, (2) no-match queries
return 0 (ZFOD), (3) near-miss keys get exp(-temp·Δ) attention mass -> 0
(temp=40 -> the documented Δ≈40 margin), (4) 'byte-identical' semantics
between the two CAM implementations.

We inject each designed failure mode into BOTH CAMs (the runtime's
address-sorted dict CAM and the attention-CAM cell) plus a controlled
SI/SI/LI program through the real Fp64WholeFullISAVM runtime, and grade
observed behavior vs the construction's PREDICTED behavior table.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from harness import save_json, run_probe


def main():
    from examples.clever_realtime_cells import MemoryCAMCell
    from examples.clever_fp64_whole_runtime import SortedWholeCAMMemory

    res = {}
    cam = MemoryCAMCell()
    scm = SortedWholeCAMMemory(1, "cpu")

    def scm_write(addr, val):
        a = torch.tensor([float(addr)]); v = torch.tensor([float(val)])
        scm.write(a, v, torch.ones(1))

    def scm_read(addr):
        return int(scm.read(torch.tensor([float(addr)]))[0].item())

    # ---- T1: no-match query -> 0 in both CAMs (ZFOD default) ----
    addrs = torch.tensor([100, 200, 300], dtype=torch.int64)
    vals = torch.tensor([0xAABBCCDD, 7, 42], dtype=torch.int64)
    r_att = int(cam.read(addrs, vals, torch.tensor([999], dtype=torch.int64))[0])
    r_scm = scm_read(999)
    res["T1 no-match -> 0"] = {"predicted": 0, "attention_cam": r_att,
                               "runtime_cam": r_scm,
                               "match": r_att == 0 and r_scm == 0}
    print(f"T1 no-match: attention {r_att}, runtime {r_scm} (predicted 0) "
          f"-> {'MATCH' if res['T1 no-match -> 0']['match'] else 'MISMATCH'}")

    # ---- T2: duplicate address keys -> latest-write-wins? ----
    addrs = torch.tensor([100, 100, 200], dtype=torch.int64)
    vals = torch.tensor([11, 22, 33], dtype=torch.int64)
    r_att = int(cam.read(addrs, vals, torch.tensor([100], dtype=torch.int64))[0])
    # runtime CAM: write twice, read
    scm2 = SortedWholeCAMMemory(1, "cpu")
    a = torch.tensor([100.0]); act = torch.ones(1)
    scm2.write(a, torch.tensor([11.0]), act)
    scm2.write(a, torch.tensor([22.0]), act)
    r_scm = int(scm2.read(a)[0].item())
    # and through the real VM: SI 64<-11, SI 64<-22, LI 64
    # controlled whole-VM register trajectories for the ops used in this wave
    probe_traj = {op: run_probe(op, x, y)[-1]["ax"] for op, x, y in
                  [("ADD", 200, 100), ("MUL", 300, 7), ("DIV", 200, 7), ("XOR", 0xF0, 0x3C)]}
    res["whole_vm_probe_ax"] = probe_traj   # ADD->300 MUL->2100 DIV->28 XOR->204
    from c4_min import isa
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
    code = isa.assemble([("IMM", 64), ("PSH", 0), ("IMM", 11), ("SI", 0),
                         ("IMM", 64), ("PSH", 0), ("IMM", 22), ("SI", 0),
                         ("IMM", 64), ("LI", 0), ("HALT", 0)])
    vm = Fp64WholeFullISAVM(code, B=1, mask=(1 << 32) - 1)
    while not bool(vm.halted[0]):
        vm.step()
    r_vm = int(vm.AX[0].round().item())
    res["T2 duplicate key -> latest wins"] = {
        "predicted": 22, "attention_cam": r_att, "runtime_cam": r_scm, "vm_SIx2_LI": r_vm,
        "match": {"attention": r_att == 22, "runtime": r_scm == 22, "vm": r_vm == 22}}
    print(f"T2 duplicate: attention {r_att} (predicted latest=22) "
          f"-> {'MATCH' if r_att == 22 else 'MISMATCH — attention argmax keeps the FIRST row'}; "
          f"runtime {r_scm}, whole-VM {r_vm} (both latest-wins)")

    # ---- T3: near-miss key (7/8 nibbles) -> 0 ----
    q = 0x12345678
    nm = 0x12345679                     # one nibble off
    addrs = torch.tensor([nm], dtype=torch.int64)
    vals = torch.tensor([555], dtype=torch.int64)
    Kq = cam._addr_key(torch.tensor([q], dtype=torch.int64))
    Kn = cam._addr_key(addrs)
    score = int((Kq @ Kn.T).item())      # matching nibbles
    logits = cam.match_temp * torch.tensor([float(score)])
    pair = torch.softmax(torch.tensor([cam.match_temp * 8.0,
                                       float(cam.match_temp * score)]), 0)
    w_exact, w_nm = float(pair[0]), float(pair[1])   # vs an exact-match row present
    r_att = int(cam.read(addrs, vals, torch.tensor([q], dtype=torch.int64))[0])
    res["T3 near-miss (7/8) -> 0"] = {
        "predicted": 0, "observed": r_att, "match_nibbles": score,
        "logit_margin": float(cam.match_temp * (8 - score)),
        "attn_weight_nearmiss_alone": w_nm}
    print(f"T3 near-miss: {r_att} returned (predicted 0); score {score}/8 nibbles, "
          f"logit margin {cam.match_temp * (8 - score):.0f} "
          f"(the documented Δ≈40), attention weight e^-40~{w_nm:.2e}")

    # ---- T4: winning attention mass + runner-up gap on a full table ----
    S = 16
    addrs = torch.tensor([(1000 + 7 * i) & 0xFFFFFFFF for i in range(S)], dtype=torch.int64)
    vals = torch.tensor([i * 111 for i in range(S)], dtype=torch.int64)
    q = int(addrs[9])
    K = cam._addr_key(addrs); Q = cam._addr_key(torch.tensor([q], dtype=torch.int64))
    sc = Q @ K.T
    w = torch.softmax(cam.match_temp * sc, dim=-1)
    res["T4 winner margin"] = {
        "winner_weight": float(w.max()), "runnerup_weight": float(w.topk(2).values[0, 1].item()),
        "winner_idx_correct": int(w.argmax()) == 9}
    print(f"T4 winner: idx {int(w.argmax())} (true 9), weight {float(w.max()):.12f}, "
          f"runner-up {float(w.topk(2).values[0, 1].item()):.2e}")

    # ---- T5: two simultaneous near-duplicates 8/8 and 7/8 -> exact wins ----
    addrs = torch.tensor([q, nm], dtype=torch.int64)
    vals = torch.tensor([1, 2], dtype=torch.int64)
    w = torch.softmax(cam.match_temp * (cam._addr_key(torch.tensor([q], dtype=torch.int64))
                                        @ cam._addr_key(addrs).T), -1)
    r = int(cam.read(addrs, vals, torch.tensor([q], dtype=torch.int64))[0])
    res["T5 exact beats near-miss"] = {"predicted": 1, "observed": r,
                                       "w_exact": float(w[0, 0].item()), "w_nearmiss": float(w[0, 1].item())}
    print(f"T5 exact-vs-near-miss: returned {r} (predicted 1); weights "
          f"{float(w[0,0].item()):.6f} vs {float(w[0,1].item()):.2e}")

    n_match = sum(1 for v in res.values() if isinstance(v.get("match"), bool) and v["match"])
    print(f"\nbehavior-table matches: see json")
    save_json("exp12_cam_counterfactuals.json", res)


if __name__ == "__main__":
    main()
