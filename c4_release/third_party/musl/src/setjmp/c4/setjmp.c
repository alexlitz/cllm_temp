/*
 * c4 setjmp/longjmp — c4-subset C (musl's are per-arch assembly).
 *
 * The c4 machine's registers are PC/SP/BP/AX; a call frame is (saved bp, return
 * pc) at bp. setjmp must capture enough to resume: the caller's frame pointer,
 * the return address, and the stack pointer. On c4 these are reached via the
 * intrinsics __c4_bp()/__c4_ret_pc()/__c4_sp(); longjmp restores them via
 * __c4_longjmp(). This is only pulled in if the program uses setjmp — hello and
 * cat do NOT, so this is a stub kept for completeness of the arch port.
 *
 * jmp_buf layout (bits/setjmp.h: unsigned long[6]): [0]=bp [1]=sp [2]=ret_pc
 * [3..5]=reserved.
 */
extern long __c4_bp(void);
extern long __c4_sp(void);
extern long __c4_ret_pc(void);
extern void __c4_longjmp(long bp, long sp, long ret_pc, int val);

int setjmp(long *buf)
{
	buf[0] = __c4_bp();
	buf[1] = __c4_sp();
	buf[2] = __c4_ret_pc();
	return 0;
}

void longjmp(long *buf, int val)
{
	if (val == 0) val = 1;
	__c4_longjmp(buf[0], buf[1], buf[2], val);
}
