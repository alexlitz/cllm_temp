/*
 * c4 atomics — STATIC SINGLE-THREADED target.
 *
 * The c4 VM runs one deterministic thread of control. Every "atomic" is just
 * the plain non-atomic operation (there is no other observer). musl's
 * src/internal/atomic.h synthesizes the full a_* family from these primitives,
 * so defining a_cas/a_barrier is enough; the rest fall out.
 *
 * These are written as plain C (no asm) so the c4-subset front-end can lower
 * them — no LOCK prefix, no fences, because the c4 machine is a single serial
 * step loop.
 */
#ifndef _C4_ATOMIC_ARCH_H
#define _C4_ATOMIC_ARCH_H

#define a_barrier a_barrier
static inline void a_barrier(void)
{
	/* single-threaded: nothing to order */
}

#define a_cas a_cas
static inline int a_cas(volatile int *p, int t, int s)
{
	int old = *p;
	if (old == t) *p = s;
	return old;
}

#define a_crash a_crash
static inline void a_crash(void)
{
	/* trap: hit an illegal syscall number so the driver halts the VM. */
	__c4_syscall(-1, 0, 0, 0, 0, 0, 0);
	for (;;);
}

/* everything else (a_swap, a_fetch_add, a_and, a_or, a_store, a_inc, a_dec,
 * a_spin, a_cas_p, ...) is synthesized by src/internal/atomic.h from a_cas +
 * a_barrier above — no additional c4-specific code needed. */

#endif
