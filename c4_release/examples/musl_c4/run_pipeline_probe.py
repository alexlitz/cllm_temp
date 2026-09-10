import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_doom/id_port")
sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release")
sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release/src")
import cpp_normalize as N
import transpile as T
import compiler32 as C
inp = sys.argv[1]
src = open(inp).read()
src = N.normalize(src)
open(inp + ".norm.c", "w").write(src)
try:
    lowered = T.transpile(src)
    open(inp + ".lowered.c", "w").write(lowered)
    print("TRANSPILE: OK %d chars" % len(lowered))
except Exception as e:
    print("TRANSPILE: FAIL", type(e).__name__, str(e)[:200]); sys.exit(1)
try:
    bc, data = C.compile_c(lowered, link_stdlib=False)
    ops = [int(w) & 0xFF for w in bc]
    print("COMPILER32: OK %d ops, op64=%d op65=%d" % (len(bc), ops.count(64), ops.count(65)))
except Exception as e:
    print("COMPILER32: FAIL", type(e).__name__, str(e)[:200]); sys.exit(2)
