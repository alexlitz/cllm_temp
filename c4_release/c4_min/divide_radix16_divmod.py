"""Byte-split radix16 DIV/MOD component compiler, derived from the CPU gate.

This module constructs finite, input-independent weights. Runtime operands
are read only by the compiled stock FFNs.
"""
from . import divide_radix16_feasibility as R
L=R.L
S=R.SCALE
F=R.FLAG_SCALE
RB=128

def small_stage1():
 c=R.Compiler()
 for k in range(1,16): c.step({L.UL:1/S,L.BL:-k/S},-.5,{L.VALID+k-1:F})
 return c

def small_stage2(digit):
 c=R.Compiler();factor=1 if digit==7 else 16
 if digit!=7:c.linear({L.UL:factor-1,L.A+digit+1:1},{L.UL:1})
 for k in range(1,16):c.gated({L.VALID+k-1:1},{L.BL:-factor},{L.UL:1})
 for bit in range(4):
  terms={L.VALID+k-1:(((k>>bit)&1)-(((k-1)>>bit)&1))/F for k in range(1,16)}
  c.linear(terms,{L.QBIT+4*(7-digit)+bit:F})
 for i in range(15):c.linear({L.VALID+i:-1},{L.VALID+i:1})
 return c

def byte_bits(c,src,dst):
 for k in range(1,256):
  writes={dst+b:float(((k>>b)&1)-(((k-1)>>b)&1)) for b in range(8) if ((k>>b)&1)!=(((k-1)>>b)&1)}
  c.step({src:1/S},k-.5,writes)

def decoder_small():
 c=R.Compiler();byte_bits(c,L.UL,RB);return[c]

def decoder_big():
 high=R.Compiler();split=R.Compiler();low=R.Compiler()
 for limb,src in enumerate((L.UL,L.UH)):
  h=L.BORROW+limb;l=L.BORROW+2+limb
  for k in range(1,256):high.step({src:1/S},256*k-.5,{h:S})
  split.linear({src:1,h:-256},{l:1})
  byte_bits(split,h,RB+16*limb+8)
  byte_bits(low,l,RB+16*limb)
 return[high,split,low]

