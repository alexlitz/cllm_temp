"""Smoke: I/O build through the plain HF greedy loop (CPU)."""
import os, sys, time
os.environ.setdefault('PYTHONHASHSEED', '0'); os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch
torch.set_num_threads(4)
from c4_min import isa, autonomous_qwen05b_io as IO, io05b_oracle as O
from transformers import DynamicCache
mode = sys.argv[1] if len(sys.argv) > 1 else 'neural'
t = time.time(); vm = IO.build_io(mode); print('build', round(time.time() - t, 1), vm.io['added_units'])
P = isa.assemble
progs = {
 'data_print': (P([("IMM", 0x10000), ("LC", 0), ("PRTF", 0), ("IMM", 0x10001), ("LC", 0), ("PRTF", 0),
                   ("IMM", 0x10002), ("LI", 0), ("HALT", 0)]), [IO.T_IB(c) for c in b'Hi!\x07'] + [IO.T_IEOF]),
 'flag_read': (P([("IMM", 0xE00004), ("LC", 0), ("PSH", 0), ("IMM", 0x10003), ("LC", 0), ("ADD", 0), ("HALT", 0)]),
               [IO.T_IB(c) for c in b'abcd'] + [IO.T_IEOF]),
 'psh_prtf': (P([("IMM", 65), ("PSH", 0), ("PRTF", 0), ("IMM", 0xFF), ("PRTF", 0), ("LI", 0), ("HALT", 0)]), [IO.T_IEOF]),
}
@torch.no_grad()
def gen(prompt, limit):
    cache = DynamicCache()
    out = vm.model(input_ids=torch.tensor([prompt]), past_key_values=cache, use_cache=True)
    nxt = int(out.logits[0, -1].argmax()); em = [nxt]
    while len(em) < limit and nxt not in (IO.EP.T_HALT, IO.T_TOOL_CALL):
        out = vm.model(input_ids=torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)
        nxt = int(out.logits[0, -1].argmax()); em.append(nxt)
    return em
for name, (code, inp) in progs.items():
    ref = O.run(code, mode, inp)
    prompt = IO.build_prompt_io(code, inp)
    em = gen(prompt, len(ref['tokens']) + 5)
    bad = next((i for i, (a, b) in enumerate(zip(em, ref['tokens'])) if a != b), None)
    print(name, 'exact' if bad is None and len(em) == len(ref['tokens']) else f'BAD at {bad}', 'stdout', ref['stdout'], 'exit', ref['exit'])
    if bad is not None:
        print('  got ', em[bad - bad % 35: bad - bad % 35 + 35]); print('  want', ref['tokens'][bad - bad % 35: bad - bad % 35 + 35])
