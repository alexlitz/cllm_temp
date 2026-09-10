/* The milestone-1 hello-world.
 *
 * Under the musl-on-c4 model this links against musl: printf() -> musl's
 * vfprintf formatting -> fwrite -> __stdout_write -> the write(2) syscall, which
 * the c4 arch lowers to __c4_syscall(SYS_write, 1, buf, n) -> the ONE c4 SYSCALL
 * opcode. The transformer computes all of musl's C; the driver services only the
 * raw write. NOTE: today this does NOT link against musl because compiler32 (the
 * c4 front-end) cannot parse musl's C — see docs/MUSL_ON_C4_MILESTONE1.md. The
 * SAME source compiles + runs byte-exact on the c4 VM + both transformer
 * backends via compiler32's builtin printf->PRTF path (baseline, no musl).
 */
#include <stdio.h>

int main(void)
{
	printf("hello, world\n");
	return 0;
}
