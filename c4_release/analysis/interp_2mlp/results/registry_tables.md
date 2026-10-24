### AM — ADD→MUL  (arith-§591/§600; ADD then MUL; d_model=21, H1=3, H2=4)

| unit | § | role (short) | reads | writes |
|---|---|---|---|---|
| L1:s_ab | §591 | nibble sum s = a+b (SiLU-saturated identity), writes the spent place-value bus and the r1 low nibble | a,b | r1bus*1,r1lo*1 |
| L1:cr_hi | §600 | carry ramp (a+b-15)_+ | a,b | r1k*1,r1lo*-16 |
| L1:cr_lo | §600 | carry ramp (a+b-16)_+ | a,b | r1k*-1,r1lo*16 |
| L2:p_lo_pos | §593 | low-half product r1lo * c (gate = c, linear) | c,r1lo | p_lo*1 |
| L2:p_lo_neg | §593 | the -SCALE half of the low product: dead by construction (silu(-S r1lo) = -0.0 for r1lo >= 1) | c,r1lo | p_lo*1 |
| L2:p_hi_pos | §593 | high-half product r1k * c: the STAGE-1 CARRY DETECTOR consumed by stage 2's operand encoding | c,r1k | p_hi*1 |
| L2:p_hi_neg | §593 | the -SCALE half of the high product (dead) | c,r1k | p_hi*1 |

cross-layer edges (L1 unit → dim → L2 unit):
- L1:s_ab → **r1lo** → L2:p_lo_pos
- L1:cr_hi → **r1lo** → L2:p_lo_pos
- L1:cr_lo → **r1lo** → L2:p_lo_pos
- L1:s_ab → **r1lo** → L2:p_lo_neg
- L1:cr_hi → **r1lo** → L2:p_lo_neg
- L1:cr_lo → **r1lo** → L2:p_lo_neg
- L1:cr_hi → **r1k** → L2:p_hi_pos
- L1:cr_lo → **r1k** → L2:p_hi_pos
- L1:cr_hi → **r1k** → L2:p_hi_neg
- L1:cr_lo → **r1k** → L2:p_hi_neg

readout: {'p_lo': 1.0, 'p_hi': 16.0}  c domain: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

### SA — SUB→ADD  (arith-§591/§600; SUB then ADD; d_model=21, H1=4, H2=3)

| unit | § | role (short) | reads | writes |
|---|---|---|---|---|
| L1:s_dif | §591 | two's-complement sum a + 15 - b (always >= 0) | a,b | r1bus*1,r1lo*1 |
| L1:tc_one | §591 | the two's-complement +1 term (constant write) | one | r1lo*1 |
| L1:bo_hi | §600 | borrow ramp (a-b+1)_+ | a,b | r1k*1,r1lo*-16 |
| L1:bo_lo | §600 | borrow ramp (a-b)_+ | a,b | r1k*-1,r1lo*16 |
| L2:s_rc | §591 | nibble sum r1 + c on the STAGE-1 OUTPUT dim r1lo | c,r1lo | r2bus*1 |
| L2:ca_hi | §600 | carry ramp (r1+c-15)_+: stage-2 wrap detector reading the stage-1 r1 dim | c,r1lo | r2bus*-16,k2*1 |
| L2:ca_lo | §600 | carry ramp (r1+c-16)_+ | c,r1lo | r2bus*16,k2*-1 |

cross-layer edges (L1 unit → dim → L2 unit):
- L1:s_dif → **r1lo** → L2:s_rc
- L1:tc_one → **r1lo** → L2:s_rc
- L1:bo_hi → **r1lo** → L2:s_rc
- L1:bo_lo → **r1lo** → L2:s_rc
- L1:s_dif → **r1lo** → L2:ca_hi
- L1:tc_one → **r1lo** → L2:ca_hi
- L1:bo_hi → **r1lo** → L2:ca_hi
- L1:bo_lo → **r1lo** → L2:ca_hi
- L1:s_dif → **r1lo** → L2:ca_lo
- L1:tc_one → **r1lo** → L2:ca_lo
- L1:bo_hi → **r1lo** → L2:ca_lo
- L1:bo_lo → **r1lo** → L2:ca_lo

readout: {'r2bus': 1.0}  c domain: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

### XA — XOR→AND  (bitwise-§593; XOR then AND; d_model=22, H1=16, H2=8)

| unit | § | role (short) | reads | writes |
|---|---|---|---|---|
| L1:xp0 | §593 | XOR bit 0: -2 * a_i b_i product | ab0,bb0 | r1b0*-2,r1bus*-2 |
| L1:xn0 | §593 | the -SCALE half of the XOR product (dead) | ab0,bb0 | r1b0*-2,r1bus*-2 |
| L1:pa0 | §593 | a_i passthrough into the XOR bit | ab0 | r1b0*1,r1bus*1 |
| L1:pb0 | §593 | b_i passthrough into the XOR bit | bb0 | r1b0*1,r1bus*1 |
| L1:xp1 | §593 | XOR bit 1: -2 * a_i b_i product | ab1,bb1 | r1b1*-2,r1bus*-4 |
| L1:xn1 | §593 | the -SCALE half of the XOR product (dead) | ab1,bb1 | r1b1*-2,r1bus*-4 |
| L1:pa1 | §593 | a_i passthrough into the XOR bit | ab1 | r1b1*1,r1bus*2 |
| L1:pb1 | §593 | b_i passthrough into the XOR bit | bb1 | r1b1*1,r1bus*2 |
| L1:xp2 | §593 | XOR bit 2: -2 * a_i b_i product | ab2,bb2 | r1b2*-2,r1bus*-8 |
| L1:xn2 | §593 | the -SCALE half of the XOR product (dead) | ab2,bb2 | r1b2*-2,r1bus*-8 |
| L1:pa2 | §593 | a_i passthrough into the XOR bit | ab2 | r1b2*1,r1bus*4 |
| L1:pb2 | §593 | b_i passthrough into the XOR bit | bb2 | r1b2*1,r1bus*4 |
| L1:xp3 | §593 | XOR bit 3: -2 * a_i b_i product | ab3,bb3 | r1b3*-2,r1bus*-16 |
| L1:xn3 | §593 | the -SCALE half of the XOR product (dead) | ab3,bb3 | r1b3*-2,r1bus*-16 |
| L1:pa3 | §593 | a_i passthrough into the XOR bit | ab3 | r1b3*1,r1bus*8 |
| L1:pb3 | §593 | b_i passthrough into the XOR bit | bb3 | r1b3*1,r1bus*8 |
| L2:yp0 | §593 | AND bit 0: product r1b0 * c_i on the STAGE-1 XOR-bit dim | cb0,r1b0 | r2bus*1 |
| L2:yn0 | §593 | the -SCALE half of AND bit 0 (dead) | cb0,r1b0 | r2bus*1 |
| L2:yp1 | §593 | AND bit 1: product r1b1 * c_i on the STAGE-1 XOR-bit dim | cb1,r1b1 | r2bus*2 |
| L2:yn1 | §593 | the -SCALE half of AND bit 1 (dead) | cb1,r1b1 | r2bus*2 |
| L2:yp2 | §593 | AND bit 2: product r1b2 * c_i on the STAGE-1 XOR-bit dim | cb2,r1b2 | r2bus*4 |
| L2:yn2 | §593 | the -SCALE half of AND bit 2 (dead) | cb2,r1b2 | r2bus*4 |
| L2:yp3 | §593 | AND bit 3: product r1b3 * c_i on the STAGE-1 XOR-bit dim | cb3,r1b3 | r2bus*8 |
| L2:yn3 | §593 | the -SCALE half of AND bit 3 (dead) | cb3,r1b3 | r2bus*8 |

cross-layer edges (L1 unit → dim → L2 unit):
- L1:xp0 → **r1b0** → L2:yp0
- L1:xn0 → **r1b0** → L2:yp0
- L1:pa0 → **r1b0** → L2:yp0
- L1:pb0 → **r1b0** → L2:yp0
- L1:xp0 → **r1b0** → L2:yn0
- L1:xn0 → **r1b0** → L2:yn0
- L1:pa0 → **r1b0** → L2:yn0
- L1:pb0 → **r1b0** → L2:yn0
- L1:xp1 → **r1b1** → L2:yp1
- L1:xn1 → **r1b1** → L2:yp1
- L1:pa1 → **r1b1** → L2:yp1
- L1:pb1 → **r1b1** → L2:yp1
- L1:xp1 → **r1b1** → L2:yn1
- L1:xn1 → **r1b1** → L2:yn1
- L1:pa1 → **r1b1** → L2:yn1
- L1:pb1 → **r1b1** → L2:yn1
- L1:xp2 → **r1b2** → L2:yp2
- L1:xn2 → **r1b2** → L2:yp2
- L1:pa2 → **r1b2** → L2:yp2
- L1:pb2 → **r1b2** → L2:yp2
- L1:xp2 → **r1b2** → L2:yn2
- L1:xn2 → **r1b2** → L2:yn2
- L1:pa2 → **r1b2** → L2:yn2
- L1:pb2 → **r1b2** → L2:yn2
- L1:xp3 → **r1b3** → L2:yp3
- L1:xn3 → **r1b3** → L2:yp3
- L1:pa3 → **r1b3** → L2:yp3
- L1:pb3 → **r1b3** → L2:yp3
- L1:xp3 → **r1b3** → L2:yn3
- L1:xn3 → **r1b3** → L2:yn3
- L1:pa3 → **r1b3** → L2:yn3
- L1:pb3 → **r1b3** → L2:yn3

readout: {'r2bus': 1.0}  c domain: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

### SS — SUB→SHL  (shift-§593+§597; SUB then SHL; d_model=20, H1=4, H2=3)

| unit | § | role (short) | reads | writes |
|---|---|---|---|---|
| L1:s_dif | §591 | two's-complement sum a + 15 - b (always >= 0) | a,b | r1bus*1,r1lo*1 |
| L1:tc_one | §591 | the two's-complement +1 term (constant write) | one | r1lo*1 |
| L1:bo_hi | §600 | borrow ramp (a-b+1)_+ | a,b | r1k*1,r1lo*-16 |
| L1:bo_lo | §600 | borrow ramp (a-b)_+ | a,b | r1k*-1,r1lo*16 |
| L2:pas_r | §597 | shift passthrough r1 (the x2^0 place value) | r1lo | r2bus*1 |
| L2:sh_pos | §593+§597 | shift amount as the LINEAR GATE: r1 * c (nibble shift r1 << 4c = r1 + 15 r1 c) | cb0,r1lo | r2bus*15 |
| L2:sh_neg | §593+§597 | the -SCALE half of the shift product (dead) | cb0,r1lo | r2bus*15 |

cross-layer edges (L1 unit → dim → L2 unit):
- L1:s_dif → **r1lo** → L2:pas_r
- L1:tc_one → **r1lo** → L2:pas_r
- L1:bo_hi → **r1lo** → L2:pas_r
- L1:bo_lo → **r1lo** → L2:pas_r
- L1:s_dif → **r1lo** → L2:sh_pos
- L1:tc_one → **r1lo** → L2:sh_pos
- L1:bo_hi → **r1lo** → L2:sh_pos
- L1:bo_lo → **r1lo** → L2:sh_pos
- L1:s_dif → **r1lo** → L2:sh_neg
- L1:tc_one → **r1lo** → L2:sh_neg
- L1:bo_hi → **r1lo** → L2:sh_neg
- L1:bo_lo → **r1lo** → L2:sh_neg

readout: {'r2bus': 1.0}  c domain: [0, 1]

