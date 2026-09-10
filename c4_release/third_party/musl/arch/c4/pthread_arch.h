/*
 * c4 pthread arch — STATIC SINGLE-THREADED target, TLS is a no-op.
 *
 * There is exactly one thread, so the "thread pointer" is a single fixed
 * driver-provided slot. __set_thread_area (called from __init_tls) is a no-op
 * on c4 (the driver hands back a static TLS block); __get_tp just returns that
 * fixed pointer via a c4 intrinsic, with no %gs segment register.
 */
extern uintptr_t __c4_get_tp(void);   /* c4 intrinsic: fixed static TLS pointer */

static inline uintptr_t __get_tp(void)
{
	return __c4_get_tp();
}

#define MC_PC __c4_pc   /* no mcontext on c4; unused for the hello/cat closure */
