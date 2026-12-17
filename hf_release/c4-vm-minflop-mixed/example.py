"""Compile and run a C program on the fp32-limb min-flop machine (host-compiled)."""
from c4vm_minflop_mixed import run_c

if __name__ == "__main__":
    r = run_c('int main(){ printf("%d\\n", 6*7); return 0; }')
    print(r.stdout.decode("latin-1"), end="")
