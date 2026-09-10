/*
 * c4 __set_thread_area — STATIC SINGLE-THREADED no-op.
 *
 * On Linux/i386 this issues set_thread_area(2) to install the %gs TLS segment.
 * The c4 machine has no segment registers and exactly one thread; the driver
 * hands back a fixed static TLS pointer (see __c4_get_tp), so installing the
 * thread area is a no-op that always succeeds. Overrides the arch .s file.
 */
int __set_thread_area(void *p)
{
	(void)p;
	return 0;
}
