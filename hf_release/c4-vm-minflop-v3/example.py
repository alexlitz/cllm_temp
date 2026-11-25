"""Compile and run a C program on the min-flop machine (compiler runs on the machine)."""
from c4vm_minflop.prompt import chat

if __name__ == "__main__":
    print(chat('int main(){ printf("%d\\n", 6*7); return 0; }'))
