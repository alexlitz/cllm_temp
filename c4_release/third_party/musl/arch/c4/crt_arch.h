/*
 * c4 arch _start.
 *
 * The stock musl crt_arch.h files are raw inline assembly that read argc/argv
 * off the initial stack and tail-call `_start_c`. The c4 machine has no
 * assembly, so _start is written in c4-subset C. The c4 VM driver seeds the
 * initial stack exactly as a Linux ELF loader would (SysV ABI init stack):
 *
 *     sp -> [ argc ][ argv[0] ... argv[argc-1] ][ NULL ][ envp[0] ... ][ NULL ][ auxv... ]
 *
 * `__c4_stack_base()` is a c4 intrinsic returning a `long*` to that argc word
 * (the driver stashes it; equivalent to i386's `mov %esp,%eax`). _start_c is
 * the arch-generic entry musl already provides (crt/crt1.c -> _start_c(p)).
 *
 * Written in the c4-subset C the compiler32 front-end accepts (int/char/ptr,
 * no struct/for/varargs): the SINGLE musl source in the whole port that is
 * authored specifically for c4, because _start is inherently arch assembly on
 * every other target.
 */
#ifndef _C4_CRT_ARCH_H
#define _C4_CRT_ARCH_H

/* c4 intrinsic: pointer to the initial-stack argc word (driver-seeded). */
extern long *__c4_stack_base(void);

/* provided by crt/crt1.c (arch-generic): reads p[0]=argc, p+1=argv, calls
 * __libc_start_main(main, argc, argv, ...). */
hidden void _start_c(long *p);

void _start(void)
{
	_start_c(__c4_stack_base());
}

#endif
