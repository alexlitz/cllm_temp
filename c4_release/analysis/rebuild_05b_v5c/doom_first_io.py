"""Reference only: run the 0.5B Doom image (c4_min/doom_image_05b) on the I/O reference VM until the first
syscall op (OPEN/READ/CLOS/PRTF/LSEEK/FSTAT/GETCHAR/PUTCHAR); report the step and the op."""
import json, pickle, sys, time
from c4_min import io05b_oracle as O, isa
code = pickle.load(open(sys.argv[1], 'rb'))
SYS = {30: 'OPEN', 31: 'READ', 32: 'CLOS', 33: 'PRTF', 40: 'LSEEK', 41: 'FSTAT', 64: 'GETCHAR', 65: 'PUTCHAR'}
m = O.Machine(code, 'tool', [])
t0 = time.time(); n = 0; limit = int(sys.argv[2])
while n < limit:
    ins = code[m.pc]
    if ins.op in SYS:
        print(json.dumps(dict(first_syscall_step=n, op=SYS[ins.op], argc=ins.imm, pc=m.pc, sp=m.sp, seconds=round(time.time() - t0, 1))))
        break
    m.step(); n += 1
    if n % 1000000 == 0:
        print(json.dumps(dict(step=n, pc=m.pc, seconds=round(time.time() - t0, 1))), flush=True)
else:
    print(json.dumps(dict(no_syscall_before=limit)))
