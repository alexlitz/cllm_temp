"""STEP 3 byte-exact: run real sbase cat (stdin path) on the c4 VM + CPU backend."""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_doom/id_port")
REPO="/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release"
sys.path.insert(0, REPO); sys.path.insert(0, REPO+"/src")
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/c4_musl_cache"); os.environ.setdefault("PYTHONHASHSEED","0")
import cpp_normalize as N, transpile as T, compiler32 as C
from c4_min import isa
import examples.coreutils_on_minflop_cpu as CU
WORD=4
_HERE=os.path.dirname(os.path.abspath(__file__))
SBASE=REPO+"/third_party/sbase"; MUSL=REPO+"/third_party/musl"
def cpp_sbase(path):
    cmd=["gcc","-E","-std=c90","-nostdinc","-U__GNUC__","-D_XOPEN_SOURCE=700","-I"+SBASE]+\
        ["-I"+MUSL+"/"+d for d in ["arch/c4","arch/generic","obj/src/internal","src/include","src/internal","obj/include","include"]]+[path]
    return subprocess.run(cmd,capture_output=True,text=True,check=True).stdout
def _strip_static_init(s): return re.sub(r'int\s+c4_static_init\s*\(\s*\)\s*\{[^}]*\}','',s)
cat_c    = T.transpile(N.normalize(cpp_sbase(SBASE+"/cat.c")))
concat_c = T.transpile(N.normalize(cpp_sbase(SBASE+"/libutil/concat.c")))
prelude = r'''
char *argv0;
int eprintf(){ return 0; }
int weprintf(){ return 0; }
int enprintf(){ return 0; }
int writeall(int fd, char *buf, int n){ int i; i=0; while(i<n){ printf("%c", buf[i]); i=i+1; } return n; }
'''
combined = prelude + _strip_static_init(concat_c) + "\n" + _strip_static_init(cat_c)
combined = re.sub(r'\bint\s+__c4_user_main', 'int __UM', combined)  # noop guard
combined = re.sub(r'\bint\s+main\s*\(', 'int __c4_user_main(', combined, count=1)
# entry: main() seeds argv=["cat"], calls static_init, then user_main(1, argv)
combined += r'''
int main(){ int *av; char *nm; c4_static_init();
  nm = "cat"; av = malloc(8); av[0] = nm; av[1] = 0;
  return __c4_user_main(1, av); }
'''
# auto-stub cross-TU symbols (strcmp etc.)
stubs_f, stubs_g, seen = [], [], set()
for _ in range(200):
    src = "".join("int %s;\n"%g for g in stubs_g)+"".join("int %s(){return 0;}\n"%f for f in stubs_f)+combined
    try: bc,data=C.compile_c(src, link_stdlib=True); break
    except SyntaxError as e:
        s=str(e); mf=re.search(r"Undefined function: (\w+)",s); mg=re.search(r"Undefined: (\w+)",s)
        if mf and mf.group(1) not in seen: seen.add(mf.group(1)); stubs_f.append(mf.group(1)); continue
        if mg and mg.group(1) not in seen: seen.add(mg.group(1)); stubs_g.append(mg.group(1)); continue
        print("COMPILE FAIL:", s[:160]); sys.exit(2)
ops=[int(w)&0xFF for w in bc]; imms=[int(w)>>8 for w in bc]
op64,op65=ops.count(64),ops.count(65)
code=CU.tag_syscalls(ops,imms,len(ops))
mem_init={CU.DATA_BASE+i:int(b)&0xFF for i,b in enumerate(data or [])}
print("COMPILED: %d ops op64=%d op65=%d stubbed_f=%s"%(len(bc),op64,op65,stubs_f))
STDIN=b"line one\nline two\nlast\n"
# native cat reference
nat=subprocess.run(["cat"],input=STDIN,capture_output=True).stdout
print("native cat stdout:", repr(nat))
# c4 VM
r,m,run=CU.ref_trace_compiler_abi(code, 200000, STDIN, dict(mem_init))
c4out=bytes(run.stdout); print("c4-VM stdout:", repr(c4out))
# CPU backend
vm=CU._build_limb(code,4,STDIN,dict(mem_init)); CU._run_to_halt(vm,200000,CU._sp_of_limb)
cpuout=bytes(vm.io.runner.stdout); print("CPU backend stdout:", repr(cpuout))
print("\n=== STEP 3: real sbase cat (stdin path) ===")
print("  cpp(sbase+musl c4 tree)->normalize->transpile.py->compiler32 : OK")
print("  c4-VM       == native cat : %s"%(c4out==nat))
print("  CPU backend == native cat : %s"%(cpuout==nat))
print("  op64/op65 : %d/%d  (varargs error path stubbed; read/write core is real sbase)"%(op64,op65))
print("  VERDICT: %s"%("CAT CORE BYTE-EXACT" if (c4out==nat and cpuout==nat and op64==0 and op65==0) else "FAIL"))
import json; json.dump({"ops":ops,"imms":imms,"data":[int(b)&0xFF for b in (data or [])],"stdin":list(STDIN)}, open("/media/data/musl_c4_work/sbase_cat.bc.json","w"))
