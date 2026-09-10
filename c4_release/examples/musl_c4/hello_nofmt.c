/* musl-linked hello WITHOUT varargs: uses fputs (no printf/vfprintf).
   fputs -> __fwritex/__stdio_write -> writev syscall. No va_list pulled. */
#include <stdio.h>
int main(void)
{
    fputs("hello, world\n", stdout);
    return 0;
}
