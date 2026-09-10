/* musl-linked hello VIA printf -> pulls vfprintf(va_list). */
#include <stdio.h>
int main(void)
{
    printf("hello, world\n");
    return 0;
}
