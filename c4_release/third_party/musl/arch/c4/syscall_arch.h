/*
 * musl arch port for the "c4" transformer target.
 *
 * The c4 machine has NO inline assembly and NO `int $0x80` / `syscall`
 * instruction: it is a transformer-computed VM whose only OS boundary is a
 * single primitive, the c4 `syscall` opcode (a tagged ECALL). The compiler32
 * front-end lowers a call to the intrinsic `__c4_syscall(n, a1..a6)` to that
 * one opcode; the c4 VM driver then services the raw Linux syscall number `n`
 * (write/read/open/close/lseek/brk/mmap/exit_group/ioctl/fstat/...).
 *
 * This mirrors i386/syscall_arch.h's __syscallN inline surface exactly, so the
 * generic musl sources (which call __syscall0..6 via the syscall.h macros)
 * compile unchanged. off_t is 64-bit; the LL splitters pass the two 32-bit
 * halves, identical to i386.
 *
 * The intrinsic prototype (resolved by compiler32 as a builtin `Sys` symbol
 * emitting the c4 SYSCALL opcode; see docs/MUSL_ON_C4_MILESTONE1.md):
 *     long __c4_syscall(long n, long a1, long a2, long a3, long a4, long a5, long a6);
 */
#ifndef _C4_SYSCALL_ARCH_H
#define _C4_SYSCALL_ARCH_H

/* off_t (64-bit) is passed as two 32-bit longs, low then high — same ABI as
 * i386. _O variants are for the *64 syscalls where the kernel wants hi,lo. */
#define __SYSCALL_LL_E(x) \
((union { long long ll; long l[2]; }){ .ll = x }).l[0], \
((union { long long ll; long l[2]; }){ .ll = x }).l[1]
#define __SYSCALL_LL_O(x) __SYSCALL_LL_E((x))

/* The single OS-boundary primitive. On the c4 VM this is ONE opcode (a tagged
 * ECALL): the transformer computes all of musl's C up to this point, the driver
 * performs only the raw kernel effect and returns the result in AX. */
extern long __c4_syscall(long, long, long, long, long, long, long);

static inline long __syscall0(long n)
{
	return __c4_syscall(n, 0, 0, 0, 0, 0, 0);
}
static inline long __syscall1(long n, long a1)
{
	return __c4_syscall(n, a1, 0, 0, 0, 0, 0);
}
static inline long __syscall2(long n, long a1, long a2)
{
	return __c4_syscall(n, a1, a2, 0, 0, 0, 0);
}
static inline long __syscall3(long n, long a1, long a2, long a3)
{
	return __c4_syscall(n, a1, a2, a3, 0, 0, 0);
}
static inline long __syscall4(long n, long a1, long a2, long a3, long a4)
{
	return __c4_syscall(n, a1, a2, a3, a4, 0, 0);
}
static inline long __syscall5(long n, long a1, long a2, long a3, long a4, long a5)
{
	return __c4_syscall(n, a1, a2, a3, a4, a5, 0);
}
static inline long __syscall6(long n, long a1, long a2, long a3, long a4, long a5, long a6)
{
	return __c4_syscall(n, a1, a2, a3, a4, a5, a6);
}

/* Single-threaded static target: no vsyscall/vDSO indirection. */
#define VDSO_USEFUL

#endif
