#!/usr/bin/env python3
"""aot_compile.py -- AOT-compile a C4IMG32 c4 program to a WebAssembly module.

Instead of a WASM *interpreter* that dispatches c4 opcodes at runtime (the ~13
fps browser build), this lowers each c4 opcode to fixed WASM instructions and
bakes the whole c4 control-flow graph into native WASM control flow, so V8's
TurboFan compiles straight-line code (no per-op decode / dispatch).

------------------------------------------------------------------------------
DESIGN
------------------------------------------------------------------------------
BASIC BLOCKS.  The program is split at code idx 0, at every branch target (the
imm of JMP/JSR/BZ/BNZ), and immediately after every JMP/JSR/BZ/BNZ/LEV/EXIT/MALC.
E1M1 -> ~15k blocks.

CHUNKED FUNCTIONS.  V8 caps a single wasm function at ~7.6 MB of code, so the
~15k blocks are partitioned into contiguous ranges of CHUNK blocks each; every
chunk becomes one wasm function chunk_c(): the sea-of-blocks dispatch over just
its blocks.  Control flow that stays INSIDE a chunk (fall-through, local loops,
local branches) is a plain intra-function `br` (fast, no call).  A transfer whose
target block is in ANOTHER chunk sets the global $blk and RETURNS to the
trampoline, which re-enters the owning chunk.  Hot inner render/game loops are
local -> stay in-function -> full TurboFan speed.

    (func chunk_c
      (loop $L                                   ; re-dispatch on $blk (this chunk)
        (block b_hi ... (block b_lo
            (br_table  <local labels> DEFAULT (i32.sub (local.get blk) LO)))
          end b_lo)   <CODE for block LO>
          ...
        end b_hi)     <CODE for block HI>
        <DEFAULT: spill $blk, return>            ; target not in this chunk
      ))

TRAMPOLINE  run(max_cycles:i64)->i64 :
    reload regs; loop { if halt||cyc>=max break; call chunk_of[blk div CHUNK]; }
Cross-chunk / budget checks live here + at each chunk's loop head.

COMPUTED JUMPS / FN-PTRS.  The c4 ISA has NO indirect-call opcode: every
JMP/JSR/BZ/BNZ imm is a compile-time constant.  The Doom port dispatches function
pointers as integer IDs through if/else `call_draw0(id)` chains -> plain direct
JSRs.  The ONLY runtime-computed target is a JSR *return* (LEV): it pops a byte-PC
pushed by a JSR (always a block start).  A BLOCKMAP table (op_idx -> block idx)
resolves it; if that block is in this chunk we br locally, else return to the
trampoline.  Exact.

BYTE-EXACT.  Each opcode mirrors src/vm.rs run_fold W32 semantics: 4-byte LE
VALUE loads/stores, STRIDE-8 stack slots, i32 wrap arithmetic, arithmetic SHR,
signed cmp, trunc-toward-zero DIV/MOD with y==0 -> 0.  Memory is the SAME arena;
syscalls call a host import with the interpreter's ABI.
"""
import struct, sys, argparse, json
from pathlib import Path

# ---- opcodes (must match src/vm.rs) ----
LEA,IMM,JMP,JSR,BZ,BNZ,ENT,ADJ,LEV,LI,LC,SI,SC,PSH = range(14)
OR,XOR,AND,EQ,NE,LT,GT,LE,GE,SHL,SHR,ADD,SUB,MUL,DIV,MOD = range(14,30)
OPEN,READ,CLOS,PRTF,MALC,FREE,MSET,MCMP,EXIT,NOP,LSEEK,FSTAT = range(30,42)
GETCHAR,PUTCHAR = 64,65
STRIDE = 8
SYS_OPS = {OPEN,READ,CLOS,PRTF,LSEEK,FSTAT,PUTCHAR,GETCHAR}

CHUNK = 1200  # max BLOCKS per wasm function
CHUNK_OPS = 90_000  # max cumulative OPS per wasm function (V8 ~7.6MB per-fn cap, WITH resume ladder)
BLOCK_CUT = 20_000  # subdivide any straight-line block longer than this
import os
DEBUG_PC = os.environ.get("AOT_DEBUG_PC") == "1"
JOURNAL = os.environ.get("AOT_JOURNAL") == "1"  # draft-API memory-write journal build  # spill op idx to gPC each op

# ============================ LEB128 + WASM encoder ==========================
def u32(n):
    out=bytearray()
    while True:
        b=n&0x7f; n>>=7
        if n: out.append(b|0x80)
        else: out.append(b); break
    return bytes(out)

def sleb(n):
    out=bytearray(); more=True
    while more:
        b=n&0x7f; n>>=7
        if (n==0 and not (b&0x40)) or (n==-1 and (b&0x40)): more=False
        else: b|=0x80
        out.append(b)
    return bytes(out)

def vec(items): return u32(len(items))+b"".join(items)
def name(s): b=s.encode(); return u32(len(b))+b

I32=0x7f; I64=0x7e; VOID=0x40
class W:
    LOOP=b'\x03'; BLOCK=b'\x02'; IF=b'\x04'; ELSE=b'\x05'; END=b'\x0b'
    BR=b'\x0c'; BR_IF=b'\x0d'; BR_TABLE=b'\x0e'; RETURN=b'\x0f'; CALL=b'\x10'
    CALL_INDIRECT=b'\x11'
    UNREACHABLE=b'\x00'; DROP=b'\x1a'
    LOCAL_GET=b'\x20'; LOCAL_SET=b'\x21'; LOCAL_TEE=b'\x22'
    GLOBAL_GET=b'\x23'; GLOBAL_SET=b'\x24'
    I32_LOAD=b'\x28'; I32_LOAD8_S=b'\x2c'
    I32_STORE=b'\x36'; I32_STORE8=b'\x3a'
    I32_CONST=b'\x41'; I64_CONST=b'\x42'
    I32_EQZ=b'\x45'; I32_EQ=b'\x46'; I32_NE=b'\x47'; I32_LT_S=b'\x48'
    I32_GT_S=b'\x4a'; I32_LE_S=b'\x4c'; I32_GE_S=b'\x4e'
    I64_LT_U=b'\x54'; I64_GE_U=b'\x5a'
    I32_ADD=b'\x6a'; I32_SUB=b'\x6b'; I32_MUL=b'\x6c'; I32_DIV_S=b'\x6d'; I32_DIV_U=b'\x6e'
    I32_REM_S=b'\x6f'; I32_AND=b'\x71'; I32_OR=b'\x72'; I32_XOR=b'\x73'
    I32_SHL=b'\x74'; I32_SHR_S=b'\x75'; I32_SHR_U=b'\x76'
    I64_ADD=b'\x7c'

def _s32(n):
    # normalize any int to its signed-32-bit interpretation (i32.const takes a
    # SIGNED LEB whose bit pattern is the constant; 0x80000000 -> -2147483648).
    n &= 0xffffffff
    return n - (1<<32) if n & 0x80000000 else n
def c_i32(n): return W.I32_CONST+sleb(_s32(n))
def c_i64(n): return W.I64_CONST+sleb(n)
def memarg(a,o): return u32(a)+u32(o)

# ============================================================================
def parse_c4img32(raw):
    assert raw[:8]==b"C4IMG32\0", "bad magic"
    n_code,n_data,data_base,stack_top,mem_size,n_argc=struct.unpack("<IIIIII",raw[8:32])
    off=32; ops=[]; imms=[]
    for _ in range(n_code):
        op=raw[off]; imm=struct.unpack("<q",raw[off+1:off+9])[0]; off+=9
        ops.append(op if op<128 else op-256); imms.append(imm)
    dat=raw[off:off+n_data]; off+=n_data
    argc_at={}
    for _ in range(n_argc):
        if off+8>len(raw): break
        idx,ac=struct.unpack("<II",raw[off:off+8]); off+=8
        if idx<n_code: argc_at[idx]=ac
    return dict(n_code=n_code,ops=ops,imms=imms,data=bytes(dat),data_base=data_base,
                stack_top=stack_top,mem_size=mem_size,argc_at=argc_at)


def build(img):
    ops=img["ops"]; imms=img["imms"]; n=img["n_code"]
    data=img["data"]; data_base=img["data_base"]; mem_size=img["mem_size"]
    argc_at=img["argc_at"]

    # ---- basic blocks ----
    starts={0}
    for i in range(n):
        op=ops[i]
        if op in (JMP,JSR,BZ,BNZ):
            starts.add(imms[i])
            if i+1<n: starts.add(i+1)
        elif op in (LEV,EXIT,MALC):
            if i+1<n: starts.add(i+1)
    starts=sorted(s for s in starts if 0<=s<n)
    # subdivide giant straight-line blocks (up to ~124K ops in E1M1) so no
    # single emitted block blows V8's per-function size cap; cuts are at op
    # boundaries inside the block -- branch targets are unaffected, the pieces
    # chain via ordinary fall-through gotos.
    cut=set(starts)
    prev=0
    for s_ in list(starts)+[n]:
        if s_-prev>BLOCK_CUT:
            c=prev+BLOCK_CUT
            while c<s_:
                cut.add(c); c+=BLOCK_CUT
        prev=s_
    starts=sorted(cut)
    blk_of={s:k for k,s in enumerate(starts)}
    N=len(starts)

    # BLOCKMAP: op_idx -> block idx, in a page-aligned region past the arena.
    # CHUNKMAP (right after it): block idx -> chunk idx (blocks have wildly
    # uneven sizes -- up to 124K ops in one block -- so chunks are cut by a
    # cumulative-OPS budget plus a block-count cap, not a fixed block count).
    map_base=(mem_size+0xFFFF)&~0xFFFF
    chunkmap_base=map_base+n*4
    map_bytes=n*4+N*4
    total_pages=(map_base+map_bytes+0xFFFF)//0x10000

    # chunk partition: contiguous block ranges cut by cumulative ops budget
    blkend=[starts[k+1] if k+1<N else n for k in range(N)]
    chunk_ranges=[]; chunk_id=[0]*N
    cur_lo=0; cur_ops=0
    for k in range(N):
        sz=blkend[k]-starts[k]
        if cur_ops+sz>CHUNK_OPS and k>cur_lo:
            chunk_ranges.append((cur_lo,k)); cur_lo=k; cur_ops=0
        chunk_id[k]=len(chunk_ranges); cur_ops+=sz
        if k-cur_lo+1>=CHUNK:
            chunk_ranges.append((cur_lo,k+1)); cur_lo=k+1; cur_ops=0
    if cur_lo<N: chunk_ranges.append((cur_lo,N))
    nchunks=len(chunk_ranges)
    def chunk_of_block(k): return chunk_id[k]

    # ---- globals / locals / imports ----
    # locals in a chunk fn: param0 = max_cycles(i64)
    L_MAX,L_BLK,L_AX,L_SP,L_BP,L_CYC,L_T0,L_T1,L_ADDR,L_RES = 0,1,2,3,4,5,6,7,8,9
    G_AX,G_SP,G_BP,G_BLK,G_CYC,G_HALT,G_EXIT,G_PC = range(8)
    G_RESUME=8   # byte-pc of the op to resume at mid-block (-1 = none)
    # imported: 0 syscall, 1 malc, 2 journal(addr,val), 3 journal8(addr,b).
    F_SYSCALL,F_MALC,F_JOURNAL,F_JOURNAL8=0,1,2,3
    FN_CHUNK0=4
    FN_RUN=FN_CHUNK0+nchunks   # trampoline is last

    def spill():
        b=bytearray()
        for l,g in ((L_BLK,G_BLK),(L_AX,G_AX),(L_SP,G_SP),(L_BP,G_BP)):
            b+=W.LOCAL_GET+u32(l)+W.GLOBAL_SET+u32(g)
        b+=W.LOCAL_GET+u32(L_CYC)+W.GLOBAL_SET+u32(G_CYC)
        return bytes(b)
    def reload():
        b=bytearray()
        for l,g in ((L_BLK,G_BLK),(L_AX,G_AX),(L_SP,G_SP),(L_BP,G_BP)):
            b+=W.GLOBAL_GET+u32(g)+W.LOCAL_SET+u32(l)
        b+=W.GLOBAL_GET+u32(G_CYC)+W.LOCAL_SET+u32(L_CYC)
        b+=W.GLOBAL_GET+u32(G_RESUME)+W.LOCAL_SET+u32(L_RES)
        return bytes(b)
    def ld():  return W.I32_LOAD+memarg(0,0)   # align hint 0 (byte): c4 mem is byte-addressable
    L_JA,L_JV = 10,11   # journal scratch locals (addr/value)
    def st():
        if not JOURNAL:
            return W.I32_STORE+memarg(0,0)
        # (addr, val) on stack -> store, then report (addr,val) to the host.
        # For the DRAFT-API journal build only; costs ~2x on stores.
        return (W.LOCAL_SET+u32(L_JV)+W.LOCAL_TEE+u32(L_JA)+W.LOCAL_GET+u32(L_JV)
                +W.I32_STORE+memarg(0,0)
                +W.LOCAL_GET+u32(L_JA)+W.LOCAL_GET+u32(L_JV)+W.CALL+u32(F_JOURNAL))

    def div_expr(lx,ly):
        b=bytearray()
        b+=W.LOCAL_GET+u32(ly)+W.I32_EQZ+W.IF+bytes([I32])
        b+=c_i32(0)
        b+=W.ELSE
        b+=W.LOCAL_GET+u32(ly)+c_i32(-1)+W.I32_EQ+W.IF+bytes([I32])
        b+=c_i32(0)+W.LOCAL_GET+u32(lx)+W.I32_SUB       # -x  == x / -1 (INT_MIN safe)
        b+=W.ELSE
        b+=W.LOCAL_GET+u32(lx)+W.LOCAL_GET+u32(ly)+W.I32_DIV_S
        b+=W.END+W.END
        return bytes(b)
    def mod_expr(lx,ly):
        b=bytearray()
        b+=W.LOCAL_GET+u32(ly)+W.I32_EQZ+W.IF+bytes([I32])
        b+=c_i32(0)
        b+=W.ELSE
        b+=W.LOCAL_GET+u32(ly)+c_i32(-1)+W.I32_EQ+W.IF+bytes([I32])
        b+=c_i32(0)                                     # x % -1 == 0
        b+=W.ELSE
        b+=W.LOCAL_GET+u32(lx)+W.LOCAL_GET+u32(ly)+W.I32_REM_S
        b+=W.END+W.END
        return bytes(b)

    # A "go to block idx tgt" from inside CODE, given current re-dispatch depth d
    # (depth to this chunk's loop $L) and the chunk's [lo,hi) block range.
    #   * tgt in [lo,hi): (local.set blk tgt)(br d)   -- stay in chunk
    #   * else          : (global.set G_BLK tgt) spill; return tgt-as-i64? No: we
    #                     return to trampoline. Chunk fn returns void; trampoline
    #                     reads G_BLK. So: (local.set blk tgt) spill (return).
    def goto_const(tgt,d,lo,hi):
        if lo<=tgt<hi:
            return c_i32(tgt)+W.LOCAL_SET+u32(L_BLK)+W.BR+u32(d)
        else:
            return c_i32(tgt)+W.LOCAL_SET+u32(L_BLK)+spill_ret()
    def spill_ret():
        return spill()+W.RETURN

    # emit CODE for block k within chunk range [lo,hi); d = depth to loop $L.
    def code_block(k,d,lo,hi):
        # RESUME LADDER: the per-op budget exit may stop mid-block; on re-entry
        # we must resume at the recorded op, NOT re-execute the block from its
        # start. Each op gets its own labeled block (nested a_0..a_{p-1}); a
        # br_if ladder at the innermost point jumps to the resume op. Normal
        # entry has L_RES == -1 -> falls through to op 0 (cost: 2 instr + one
        # compare+br_if per op per block ENTRY, not per op execution).
        b=bytearray()
        i0=starts[k]; end=starts[k+1] if k+1<N else n
        idxs=list(range(i0,end)); p=len(idxs)
        term=False
        for _ in range(p):
            b+=W.BLOCK+bytes([VOID])
        # stash resume into a scratch, then ALWAYS clear local+global so the
        # flag cannot leak into a later block / a later trampoline dispatch.
        b+=W.LOCAL_GET+u32(L_RES)+W.LOCAL_SET+u32(L_T0)
        b+=c_i32(-1)+W.LOCAL_SET+u32(L_RES)+c_i32(-1)+W.GLOBAL_SET+u32(G_RESUME)
        for j,ii in enumerate(idxs):
            b+=W.LOCAL_GET+u32(L_T0)+c_i32(ii*8)+W.I32_EQ+W.BR_IF+u32(j)
        for j,ii in enumerate(idxs):
            b+=W.END   # close a-block; br_if label j lands here (start of op j)
            i=ii
            op=ops[i]; imm=imms[i]
            if DEBUG_PC:
                b+=c_i32(i*8)+W.GLOBAL_SET+u32(G_PC)   # trace: last-executed op idx
            # EXACT cycle-budget stop, BEFORE increment+body: an op executes
            # iff its pre-cycle < max (c4vm32.py max_cycles semantics). Checking
            # after the increment would count-but-skip the boundary op.
            # REQUIRED for byte-exact input timing: Doom polls stdin via
            # getchar, so WHEN stdin bytes land relative to pause points is
            # semantically visible -- the reference pauses at exact 5M-cycle
            # boundaries.
            b+=W.LOCAL_GET+u32(L_CYC)+W.LOCAL_GET+u32(L_MAX)+W.I64_GE_U+W.IF+bytes([VOID])
            b+=c_i32(i*8)+W.GLOBAL_SET+u32(G_RESUME)
            b+=spill()+W.RETURN
            b+=W.END
            b+=W.LOCAL_GET+u32(L_CYC)+c_i64(1)+W.I64_ADD+W.LOCAL_SET+u32(L_CYC)
            term=False
            if op==LI:
                b+=W.LOCAL_GET+u32(L_AX)+ld()+W.LOCAL_SET+u32(L_AX)
            elif op==LEA:
                b+=W.LOCAL_GET+u32(L_BP)+c_i32(imm)+W.I32_ADD+W.LOCAL_SET+u32(L_AX)
            elif op==IMM:
                b+=c_i32(imm)+W.LOCAL_SET+u32(L_AX)
            elif op==PSH:
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_SUB+W.LOCAL_TEE+u32(L_SP)
                b+=W.LOCAL_GET+u32(L_AX)+st()
            elif op==ADD:
                b+=W.LOCAL_GET+u32(L_SP)+ld()+W.LOCAL_GET+u32(L_AX)+W.I32_ADD+W.LOCAL_SET+u32(L_AX)
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
            elif op==SUB:
                b+=W.LOCAL_GET+u32(L_SP)+ld()+W.LOCAL_GET+u32(L_AX)+W.I32_SUB+W.LOCAL_SET+u32(L_AX)
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
            elif op==SI:
                b+=W.LOCAL_GET+u32(L_SP)+ld()+W.LOCAL_SET+u32(L_ADDR)
                b+=W.LOCAL_GET+u32(L_ADDR)+W.LOCAL_GET+u32(L_AX)+st()
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
            elif op==LC:
                b+=W.LOCAL_GET+u32(L_AX)+W.I32_LOAD8_S+memarg(0,0)+W.LOCAL_SET+u32(L_AX)
            elif op==SC:
                b+=W.LOCAL_GET+u32(L_SP)+ld()+W.LOCAL_SET+u32(L_ADDR)
                b+=W.LOCAL_GET+u32(L_ADDR)+W.LOCAL_GET+u32(L_AX)
                if JOURNAL:
                    b+=(W.I32_STORE8+memarg(0,0)
                        +W.LOCAL_GET+u32(L_ADDR)+W.LOCAL_GET+u32(L_AX)+W.CALL+u32(F_JOURNAL8))
                else:
                    b+=W.I32_STORE8+memarg(0,0)
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
            elif op==ENT:
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_SUB+W.LOCAL_TEE+u32(L_SP)
                b+=W.LOCAL_GET+u32(L_BP)+st()
                b+=W.LOCAL_GET+u32(L_SP)+W.LOCAL_SET+u32(L_BP)
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(imm)+W.I32_SUB+W.LOCAL_SET+u32(L_SP)
            elif op==ADJ:
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(imm)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
            elif op==JMP:
                b+=goto_const(blk_of[imm],d,lo,hi); term=True
            elif op==BZ:
                b+=W.LOCAL_GET+u32(L_AX)+W.I32_EQZ+W.IF+bytes([VOID])
                b+=goto_bump(blk_of[imm],d+1,lo,hi)   # inside IF: depth+1
                b+=W.END
                nxt=blk_of.get(i+1, k+1 if k+1<N else k)
                b+=goto_const(nxt,d,lo,hi); term=True
            elif op==BNZ:
                b+=W.LOCAL_GET+u32(L_AX)+W.IF+bytes([VOID])
                b+=goto_bump(blk_of[imm],d+1,lo,hi)
                b+=W.END
                nxt=blk_of.get(i+1, k+1 if k+1<N else k)
                b+=goto_const(nxt,d,lo,hi); term=True
            elif op==JSR:
                ret=(i+1)*8
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_SUB+W.LOCAL_TEE+u32(L_SP)
                b+=c_i32(ret)+st()
                b+=goto_const(blk_of[imm],d,lo,hi); term=True
            elif op==LEV:
                b+=W.LOCAL_GET+u32(L_BP)+W.LOCAL_SET+u32(L_SP)
                b+=W.LOCAL_GET+u32(L_SP)+ld()+W.LOCAL_SET+u32(L_BP)
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
                b+=W.LOCAL_GET+u32(L_SP)+ld()+W.LOCAL_SET+u32(L_T0)   # T0 = ret byte-pc
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
                # blk = BLOCKMAP[pc>>3]
                b+=c_i32(map_base)+W.LOCAL_GET+u32(L_T0)+c_i32(3)+W.I32_SHR_U
                b+=c_i32(4)+W.I32_MUL+W.I32_ADD+ld()+W.LOCAL_SET+u32(L_BLK)
                # LEV target could be in or out of chunk -> always return to
                # trampoline (dynamic). Cheap + correct; returns are ~2.4% of ops.
                b+=spill_ret(); term=True
            elif op in (EQ,NE,LT,GT,LE,GE,AND,OR,XOR,SHL,SHR,MUL):
                b+=W.LOCAL_GET+u32(L_SP)+ld()+W.LOCAL_GET+u32(L_AX)
                b+={EQ:W.I32_EQ,NE:W.I32_NE,LT:W.I32_LT_S,GT:W.I32_GT_S,LE:W.I32_LE_S,
                   GE:W.I32_GE_S,AND:W.I32_AND,OR:W.I32_OR,XOR:W.I32_XOR,SHL:W.I32_SHL,
                   SHR:W.I32_SHR_S,MUL:W.I32_MUL}[op]
                b+=W.LOCAL_SET+u32(L_AX)
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
            elif op==DIV:
                b+=W.LOCAL_GET+u32(L_SP)+ld()+W.LOCAL_SET+u32(L_T0)
                b+=W.LOCAL_GET+u32(L_AX)+W.LOCAL_SET+u32(L_T1)
                b+=div_expr(L_T0,L_T1)+W.LOCAL_SET+u32(L_AX)
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
            elif op==MOD:
                b+=W.LOCAL_GET+u32(L_SP)+ld()+W.LOCAL_SET+u32(L_T0)
                b+=W.LOCAL_GET+u32(L_AX)+W.LOCAL_SET+u32(L_T1)
                b+=mod_expr(L_T0,L_T1)+W.LOCAL_SET+u32(L_AX)
                b+=W.LOCAL_GET+u32(L_SP)+c_i32(STRIDE)+W.I32_ADD+W.LOCAL_SET+u32(L_SP)
            elif op in SYS_OPS:
                argc=argc_at.get(i,0)
                b+=spill()
                b+=c_i32((i+1)*8)+W.GLOBAL_SET+u32(G_PC)
                b+=c_i32(op)+c_i32(argc)+W.CALL+u32(F_SYSCALL)
                b+=reload()
            elif op==MALC:
                b+=spill()
                b+=c_i32((i+1)*8)+W.GLOBAL_SET+u32(G_PC)
                b+=W.CALL+u32(F_MALC)
                b+=c_i32(1)+W.GLOBAL_SET+u32(G_HALT)
                b+=W.LOCAL_GET+u32(L_AX)+W.GLOBAL_SET+u32(G_EXIT)
                b+=spill()+W.RETURN; term=True
            elif op==EXIT:
                b+=c_i32(1)+W.GLOBAL_SET+u32(G_HALT)
                b+=W.LOCAL_GET+u32(L_AX)+W.GLOBAL_SET+u32(G_EXIT)
                b+=spill()+W.RETURN; term=True
            elif op==NOP:
                pass
            else:
                b+=c_i32(1)+W.GLOBAL_SET+u32(G_HALT)+c_i32(-2)+W.GLOBAL_SET+u32(G_EXIT)
                b+=spill()+W.RETURN; term=True
            if term: break
        # close any still-open a-blocks (ladder nesting), then the terminator
        # goto at the original depth d (all a-blocks closed by then).
        closed=j+1 if idxs else 0
        for _ in range(p-closed):
            b+=W.END
        if not term:
            nxt=k+1 if k+1<N else k
            b+=goto_const(nxt,d,lo,hi)
        return bytes(b)

    def goto_bump(tgt,d,lo,hi):
        # like goto_const but the local-br depth is already bumped (inside IF).
        if lo<=tgt<hi:
            return c_i32(tgt)+W.LOCAL_SET+u32(L_BLK)+W.BR+u32(d)
        else:
            return c_i32(tgt)+W.LOCAL_SET+u32(L_BLK)+spill_ret()

    # ---- build one chunk function ----
    #   (block $exit (loop $L ... br_table ... default->$exit ... )) spill;return
    def build_chunk_clean(ci):
        lo,hi=chunk_ranges[ci]
        m=hi-lo
        body=bytearray()
        body+=reload()                    # load regs from globals on (re)entry
        body+=W.BLOCK+bytes([VOID])       # $exit  (depth: outermost)
        body+=W.LOOP+bytes([VOID])        # $L
        for _ in range(m):
            body+=W.BLOCK+bytes([VOID])   # b_lo .. b_hi-1
        # from br_table point: innermost b_lo=0 ... b_hi-1=m-1, loop=m, exit=m+1
        body+=W.LOCAL_GET+u32(L_BLK)+c_i32(lo)+W.I32_SUB
        body+=W.BR_TABLE+u32(m)+b"".join(u32(j) for j in range(m))+u32(m+1)  # default->$exit
        for j in range(m):
            body+=W.END                   # end b_(lo+j)
            k=lo+j
            d=(m-1-j)                      # depth to $L
            body+=code_block(k,d,lo,hi)
        body+=W.END                       # end loop  (unreachable fallthrough)
        # $exit target lands here:
        body+=spill()+W.RETURN
        body+=W.END                       # end $exit block
        body+=W.END                       # end function
        return bytes(body),m

    # locals decl for chunk fns
    locals_decl=vec([
        u32(4)+bytes([I32]),   # 1..4 BLK,AX,SP,BP
        u32(1)+bytes([I64]),   # 5 CYC
        u32(6)+bytes([I32]),   # 6..11 T0,T1,ADDR,RES,JA,JV
    ])
    chunk_codes=[]
    for ci in range(nchunks):
        body,m=build_chunk_clean(ci)
        # chunk fn takes (i64 max) param but ignores it (budget handled in tramp).
        code=locals_decl+body
        chunk_codes.append(code)

    # ---- trampoline run(max:i64)->i64 : returns final cycle count ----
    # locals: 0 = max(i64 param). local 1 = tmp i32 (chunk idx). local 2 = cyc snapshot? not needed.
    tb=bytearray()
    # loop: if halt or cyc>=max -> break; else call chunk_of[blk];
    #   (block $done (loop $T
    #      (global.get halt) (br_if $done)          ; depth 1 (inside loop, block above)
    #      (global.get cyc) (local.get max) i64.ge_u (br_if $done)
    #      ;; chunk = blk / CHUNK ; call chunk fn via a small dispatch.
    #      (call chunk_(blk/CHUNK))  -- we need computed call: use if-chain? Too big.
    #      Use a br_table over chunk index that CALLs the right fn then br $T.
    #   ))
    # We build a nested block dispatch calling chunk fns. nchunks is small.
    tb+=W.BLOCK+bytes([VOID])     # $done  (depth grows inside)
    tb+=W.LOOP+bytes([VOID])      # $T
    # halt check
    # resume resolution: if a mid-block budget stop recorded a resume op,
    # dispatch to ITS block (blockmap lookup, same as LEV return handling).
    tb+=W.GLOBAL_GET+u32(G_RESUME)+c_i32(0)+W.I32_GE_S+W.IF+bytes([VOID])
    tb+=c_i32(map_base)+W.GLOBAL_GET+u32(G_RESUME)+c_i32(3)+W.I32_SHR_U
    tb+=c_i32(4)+W.I32_MUL+W.I32_ADD+ld()+W.GLOBAL_SET+u32(G_BLK)
    tb+=W.END
    tb+=W.GLOBAL_GET+u32(G_HALT)+W.BR_IF+u32(1)   # br $done (depth 1: loop is 0, done is 1)
    # cyc>=max check
    tb+=W.GLOBAL_GET+u32(G_CYC)+W.LOCAL_GET+u32(0)+W.I64_GE_U+W.BR_IF+u32(1)
    # dispatch: chunk = blk / CHUNK, call it. Use nested blocks + br_table.
    #   (block c0 (block c1 ... (block c_{nc-1}
    #       br_table 0..nc-1 default (i32.div_u blk CHUNK)))
    #     end c0) call chunk0 (br $T)
    #     ...
    # depth bookkeeping: inside the innermost, chunk labels c0..c_{nc-1} then loop $T then done.
    for _ in range(nchunks):
        tb+=W.BLOCK+bytes([VOID])
    tb+=c_i32(chunkmap_base)+W.GLOBAL_GET+u32(G_BLK)+c_i32(4)+W.I32_MUL+W.I32_ADD+ld()   # chunk = CHUNKMAP[blk]
    # br_table: entry c -> depth c ; default -> depth nchunks (loop $T -> re-loop, but
    # blk always valid so default unreached; route to $done at depth nchunks+1)
    tb+=W.BR_TABLE+u32(nchunks)+b"".join(u32(c) for c in range(nchunks))+u32(nchunks+1)
    for c in range(nchunks):
        tb+=W.END                  # end c_c
        # after end c_c: enclosed by c_(c+1)..c_(nc-1) (nc-1-c blocks) + loop + done
        depth_to_T=(nchunks-1-c)   # to loop $T
        tb+=W.LOCAL_GET+u32(0)+W.CALL+u32(FN_CHUNK0+c)   # pass max (ignored); returns void
        tb+=W.BR+u32(depth_to_T)   # br $T
    # after all chunk-call regions: still inside loop $T. (unreachable normally.)
    tb+=W.END                      # end loop $T
    tb+=W.END                      # end $done block
    # return cyc
    tb+=W.GLOBAL_GET+u32(G_CYC)+W.RETURN
    tb+=W.END                      # end func
    # trampoline locals: none beyond param -> empty decl
    run_code=vec([])+bytes(tb)

    # ================= assemble module =================
    t_chunk=b"\x60"+vec([bytes([I64])])+vec([])         # (i64)->()
    t_sys=b"\x60"+vec([bytes([I32]),bytes([I32])])+vec([])
    t_malc=b"\x60"+vec([])+vec([])
    t_run=b"\x60"+vec([bytes([I64])])+vec([bytes([I64])])
    # type indices: 0 chunk, 1 sys, 2 malc, 3 run
    types=vec([t_chunk,t_sys,t_malc,t_run])

    imp_sys=name("env")+name("syscall")+b"\x00"+u32(1)
    imp_malc=name("env")+name("malc")+b"\x00"+u32(2)
    imp_jrn=name("env")+name("journal")+b"\x00"+u32(1)   # (i32,i32)->()
    imp_jr8=name("env")+name("journal8")+b"\x00"+u32(1)  # (i32,i32)->() byte write
    imp_mem=name("env")+name("memory")+b"\x02"+b"\x01"+u32(total_pages)+u32(total_pages)
    imports=vec([imp_sys,imp_malc,imp_jrn,imp_jr8,imp_mem])

    # funcs: chunk fns (type0) x nchunks, then run (type3)
    funcs=vec([u32(0)]*nchunks+[u32(3)])

    def glob(vt,init): return bytes([vt,0x01])+init+W.END
    globs=vec([glob(I32,c_i32(0)) for _ in range(3)]  # ax sp bp
              +[glob(I32,c_i32(0))]                    # blk
              +[glob(I64,c_i64(0))]                    # cyc
              +[glob(I32,c_i32(0)) for _ in range(3)]  # halt exit pc
              +[glob(I32,c_i32(-1))])                  # resume byte-pc (-1 none)

    # export run() + all 8 register globals (export kind 0x03 = global) so the JS
    # host can init sp/bp, read cyc/halt/ax/pc, and set ax after a syscall.
    exp_items=[name("run")+b"\x00"+u32(FN_RUN)]
    for gname,gidx in (("gAX",G_AX),("gSP",G_SP),("gBP",G_BP),("gBLK",G_BLK),
                       ("gCYC",G_CYC),("gHALT",G_HALT),("gEXIT",G_EXIT),("gPC",G_PC),
                       ("gRES",G_RESUME)):
        exp_items.append(name(gname)+b"\x03"+u32(gidx))
    exp_items.append(name("memory")+b"\x02"+u32(0))  # export the (imported) memory idx 0
    exports=vec(exp_items)

    code=vec([u32(len(cc))+cc for cc in chunk_codes]+[u32(len(run_code))+run_code])

    # blockmap
    blockmap=bytearray(n*4)
    for k in range(N):
        s=starts[k]; e=starts[k+1] if k+1<N else n
        bidx=struct.pack("<i",k)
        for oi in range(s,e):
            blockmap[oi*4:oi*4+4]=bidx

    def dseg(offset,payload): return u32(0)+(W.I32_CONST+sleb(offset)+W.END)+u32(len(payload))+payload
    chunkmap=b''.join(struct.pack('<i',c) for c in chunk_id)
    datas=vec([dseg(data_base,data), dseg(map_base,bytes(blockmap)), dseg(chunkmap_base,chunkmap)])

    def section(sid,payload): return bytes([sid])+u32(len(payload))+payload
    mod=b"\x00asm\x01\x00\x00\x00"
    mod+=section(1,types)
    mod+=section(2,imports)
    mod+=section(3,funcs)
    mod+=section(6,globs)
    mod+=section(7,exports)
    mod+=section(10,code)
    mod+=section(11,datas)

    meta=dict(N=N,nchunks=nchunks,chunk=CHUNK,total_pages=total_pages,map_base=map_base,journal=JOURNAL,
              mem_size=mem_size,data_base=data_base,stack_top=img["stack_top"],n_code=n,
              G=dict(ax=G_AX,sp=G_SP,bp=G_BP,blk=G_BLK,cyc=G_CYC,halt=G_HALT,exit=G_EXIT,pc=G_PC))
    return bytes(mod),meta


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--image",default="doom_interactive_level32.c4img")
    ap.add_argument("--out",default="web/browser_doom_aot.wasm")
    ap.add_argument("--meta",default="web/browser_doom_aot.meta.json")
    args=ap.parse_args()
    raw=Path(args.image).read_bytes()
    img=parse_c4img32(raw)
    print(f"image: {img['n_code']:,} instrs, {len(img['data']):,} data bytes, "
          f"data_base={img['data_base']:#x} stack_top={img['stack_top']:#x} "
          f"mem_size={img['mem_size']:#x}")
    mod,meta=build(img)
    Path(args.out).write_bytes(mod)
    Path(args.meta).write_text(json.dumps(meta))
    print(f"wrote {args.out}: {len(mod):,} bytes; {meta['N']:,} blocks in "
          f"{meta['nchunks']} chunks (CHUNK={meta['chunk']}), {meta['total_pages']:,} pages")


if __name__=="__main__":
    main()
