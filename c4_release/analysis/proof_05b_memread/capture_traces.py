"""BATTERY artefact: teacher-forced forwards of the real 0.5B model over
reference traces, recording the RMSNorm output that feeds q/k/v_proj at every
attention-bearing layer (restricted to the columns q/k/v read) plus the argmax
check of every emitted token.  Used only to (1) inventory the finite set of
query/key feature classes and (2) measure the residual envelope the proofs
assume.  CPU by default (CAP_DEVICE=cuda:N optional), chunked prefill through the ordinary KV cache.

  PYTHONPATH=. python analysis/proof_05b_memread/capture_traces.py OUT.npz id1 id2 ... [--max-steps N]
ids are corpus-sample ids, or names: base:<name> for the builder's _programs(),
src:<loop_sum|loop_mix>:<n>, asm:<name> for the adversarial shapes below.
"""
import os, sys, json
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("PYTHONHASHSEED", "0")
import numpy as np, torch
torch.set_num_threads(8)
from pathlib import Path
from c4_min import validate_autonomous_corpus88 as V
from c4_min import validate_autonomous_longrun as LRV
from c4_min import isa

ATT_LAYERS = [0, 1, 2, 3, 4, 5, 6, 22, 23]

def asm_programs():
    P = isa.assemble
    progs = {}
    # N consecutive store frames (PSH), then a load of a never-written byte
    # whose address differs from a written one in a single adjacent nibble step.
    for n in (8, 40, 80):
        progs[f"pshrun{n}"] = P([("IMM", 0x41)] + [("PSH", 0)] * n +
                                [("IMM", 0x10000 - 4 * n - 4 + 0), ("LI", 0),
                                 ("IMM", 0x10000 - 4 * n), ("LI", 0),
                                 ("IMM", 0x10000 - 8), ("LC", 0), ("HALT", 0)])
    # Sink-starvation shape: the load address is left in AX before a run of n
    # store frames, so the nearest zero sink is n frames back; the byte read
    # (never written) is one nibble step below a written byte.
    for n in (25, 29, 33, 34, 35, 37, 41, 45, 61):
        low = 0x10000 - 4 * n
        progs[f"pshgap{n}"] = P([("IMM", low - 1)] + [("PSH", 0)] * n + [("LC", 0), ("HALT", 0)])
    return progs

def main():
    out_path = sys.argv[1]
    args = sys.argv[2:]
    max_steps = 4096
    if "--max-steps" in args:
        i = args.index("--max-steps"); max_steps = int(args[i + 1]); del args[i:i + 2]
    A, src = V.load_model_source(Path("c4_min/autonomous_qwen05b_divmod_endpark.py"))
    device = os.environ.get("CAP_DEVICE", "cpu")
    if device.startswith("cuda"):
        import time
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        while torch.cuda.mem_get_info(device)[0] < 3.6 * 2**30:   # wait for free memory
            time.sleep(20)
    vm = A.build(device=device)
    model = vm.model
    z = {}
    cols = {}
    for L in ATT_LAYERS:
        a = model.model.layers[L].self_attn
        c = set()
        for nm in ("q_proj", "k_proj", "v_proj"):
            c |= set(getattr(a, nm).weight.count_nonzero(dim=0).nonzero()[:, 0].tolist())
        cols[L] = torch.tensor(sorted(c))
        z[f"cols_L{L}"] = cols[L].numpy()
    grabbed = {}
    hooks = []
    for L in ATT_LAYERS:
        def mk(L):
            def hook(mod, inp):
                grabbed.setdefault(L, []).append(inp[0][0][:, cols[L].to(inp[0].device)].cpu())
            return hook
        hooks.append(model.model.layers[L].self_attn.q_proj.register_forward_pre_hook(mk(L)))
    samples = {s["id"]: s for s in json.loads(V.SAMPLE.read_text())}
    summary = []
    for name in args:
        if name.startswith("base:"):
            code = A._programs()[name[5:]]
        elif name.startswith("asm:"):
            code = asm_programs()[name[4:]]
        elif name.startswith("src:"):
            _, nm, n = name.split(":")
            code = V.compile_case(dict(id=-1, desc=name, src=LRV.LONG_SOURCES[nm].format(n=int(n)), expected=0))[0]
        else:
            code = V.compile_case(samples[int(name)])[0]
        trace = A.ref_steps(code, max_steps=max_steps)
        halted = bool(trace and trace[-1]["halt"])
        prompt = A.build_prompt(code)
        exp = LRV.expected_tokens(A, trace, halted)
        ids = prompt + exp
        grabbed.clear()
        from transformers import DynamicCache
        cache = DynamicCache()
        preds = []
        with torch.no_grad():
            for s in range(0, len(ids), 256):
                o = model(input_ids=torch.tensor([ids[s:s + 256]], device=device), past_key_values=cache, use_cache=True)
                preds.append(o.logits[0].argmax(-1).cpu())
        preds = torch.cat(preds).numpy()
        idsa = np.array(ids)
        ok = (preds[len(prompt) - 1:-1] == idsa[len(prompt):])
        key = name.replace(":", "_")
        z[f"{key}_ids"] = idsa
        z[f"{key}_nprompt"] = np.array([len(prompt)])
        z[f"{key}_ops"] = np.array([int(st.get("op", -1)) if isinstance(st, dict) else -1 for st in trace])
        for L in ATT_LAYERS:
            z[f"{key}_x{L}"] = torch.cat(grabbed[L]).numpy()
        summary.append(dict(name=name, instructions=len(code), steps=len(trace), halted=halted,
                            tokens=len(ids), emitted_checked=int(ok.size), emitted_exact=int(ok.sum()),
                            first_bad=int(np.argmin(ok)) if not ok.all() else None))
        print(summary[-1], flush=True)
    z["names"] = np.array([n.replace(":", "_") for n in args])
    np.savez_compressed(out_path, **z)
    json.dump(dict(model_source=src["sha256"], cases=summary), open(out_path + ".json", "w"), indent=1)

if __name__ == "__main__":
    main()
