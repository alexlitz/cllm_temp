/* A hello that LINKS a REAL musl translation unit (src/string/strlen.c) and
   uses it.  NO varargs in the program's own code.  The greeting is a GLOBAL
   string (transpile.py's literal-aware global init path); output via
   printf("%s") (compiler-ABI PRTF syscall; op64/op65 = 0). */
#include <string.h>
#include <stdio.h>
char *msg = "hello, world\n";
int main(void)
{
    size_t n = strlen(msg);       /* <-- real musl strlen */
    printf("%s", msg);
    return (int)(n - 13);          /* 0 iff musl strlen == 13 */
}
