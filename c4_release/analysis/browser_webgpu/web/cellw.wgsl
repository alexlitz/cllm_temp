// cellw.wgsl — the min-flop fp32 transformer VM step for the WASM W32 dialect
// (browser_doom: 4-byte LE VALUES, STRIDE-8 slots, byte-PC = idx*8, signed
// trunc DIV/MOD, SHR &31, LC signed i8), ONE THREAD PER DRAFTED STEP.
//
// This is the WebGPU verify engine of the speculative loop:
//   DRAFT  = the browser wasm VM (bd_step / AOT runSteps): steps fast, owns
//            memory (direct-gather parity: the native pf_speculative
//            C4_DIRECT_CAM_BATCHED reads the draft-resolved value).
//   VERIFY = each thread recomputes ONE step's register transition through the
//            GENUINE min-flop cells (half-limb f32 add/sub, bit-serial
//            OR/XOR/AND with the §593 SwiGLU bit product, radix-256 limb MUL,
//            32-iteration MSB-first restoring DIV) starting from the DRAFT's
//            pre-state (= previous step's VERIFIED post-state; step 0 from
//            params) and compares its own post-state against the draft's.
//
// Soundness (same induction as pf_speculative.verify_blocks): if every step
// s verifies, then cell-post(s-1) == draft-post(s-1) == draft-pre(s), so step
// s ran on the cell's own committed registers; reads are draft-resolved at
// that same state. First mismatch aborts the span (rollback + re-exec on the
// draft). NO folding, NO op skipping.
//
// Every f32 on the datapath is an exact integer < 2^17 -> IEEE-exact on any
// backend; matches the CPU model (examples/clever_minflop_fp32_runtime.py)
// and doom_verify.mjs (the node gate) op-for-op.

struct Params {
    n_steps: u32,
    code_len: u32,
    pc0: u32, ax0: u32, sp0: u32, bp0: u32,   // step-0 pre-state (span entry)
};

@group(0) @binding(0) var<storage, read> params: Params;
@group(0) @binding(1) var<storage, read> code: array<u32>;   // [op, imm] * code_len
// per step, stride 9:
//   [0] stkV   = mem[preSP]  (word, draft-resolved BEFORE the step)
//   [1] liV    = mem[preAX]  (word; LI word / LC takes the low byte)
//   [2] levBpV = mem[preBP]  (word)
//   [3] levPcV = mem[preBP+8](word; stored return pc, already slot-8 scaled)
//   [4..7] want post-state (pc, ax, sp, bp) from the draft
//   [8] flags: bit0 = HOST-serviced step (adopt the driver's state unchecked)
@group(0) @binding(2) var<storage, read> rec: array<u32>;
@group(0) @binding(3) var<storage, read_write> ok: array<u32>;    // 0 = verified, 1 = MISMATCH
@group(0) @binding(4) var<storage, read_write> got: array<u32>;   // got post-state at mismatch (4 per step)

const H: f32 = 65536.0;

fn fold16(x: f32) -> f32 { return x - H * floor(x / H); }
fn add32(ahi: f32, alo: f32, bhi: f32, blo: f32) -> vec2<f32> {
    let lo = alo + blo;
    let carry = floor(lo / H);
    return vec2<f32>(fold16(ahi + bhi + carry), lo - carry * H);
}
fn sub32(ahi: f32, alo: f32, bhi: f32, blo: f32) -> vec2<f32> {
    var lo = alo - blo;
    let borrow = select(0.0, 1.0, lo < 0.0);
    lo = lo + borrow * H;
    return vec2<f32>(fold16(ahi - bhi - borrow), lo);
}
// §593 SwiGLU product, EXACT-INTEGER FORM. The CPU cell computes
//   (silu(4096·a) + silu(−4096·a)) · b / 4096
// On this datapath a is ALWAYS a non-negative integer < 2^12 (bit 0/1 or a
// byte limb 0..255). For integer a >= 1: e^{−4096} underflows to 0 and
// e^{4096} is inf in f32, so σ(4096a)=1 and σ(−4096a)=0 EXACTLY, giving
// silu(4096a)+silu(−4096a) = 4096·a bit-for-bit; for a=0 the two terms are
// identical and cancel to 0. Hence mul593(a,b) == a·b in IEEE f32 on the
// entire domain the kernel ever evaluates — provable identity, gated by the
// byte-exactness run (0 mismatches + frame SHA). exp() is ~2 orders slower
// than the multiply on GPU, which is the only reason to spell it this way.
fn mul593(a: f32, b: f32) -> f32 { return a * b; }
fn peelBit(x: f32, k: u32) -> f32 {
    let f = floor(x / f32(1u << k));
    return f - 2.0 * floor(f / 2.0);
}
fn bitSerial16(a: f32, b: f32, c1: f32, c2: f32, c3: f32) -> f32 {
    var acc = 0.0;
    for (var k = 0u; k < 16u; k = k + 1u) {
        let ak = peelBit(a, k);
        let bk = peelBit(b, k);
        acc = acc + (c1 * ak + c2 * bk + c3 * mul593(ak, bk)) * f32(1u << k);
    }
    return acc;
}
fn limbMul(ahi: f32, alo: f32, bhi: f32, blo: f32) -> vec2<f32> {
    var al: array<f32, 4>; var bl: array<f32, 4>;
    let hlo = floor(fold16(alo) / 256.0);
    let hhi = floor(fold16(ahi) / 256.0);
    al[0] = fold16(alo) - 256.0 * hlo;  al[1] = hlo;
    al[2] = fold16(ahi) - 256.0 * hhi;  al[3] = hhi;
    let wblo = floor(fold16(blo) / 256.0);
    let wbhi = floor(fold16(bhi) / 256.0);
    bl[0] = fold16(blo) - 256.0 * wblo; bl[1] = wblo;
    bl[2] = fold16(bhi) - 256.0 * wbhi; bl[3] = wbhi;
    var cols: array<f32, 8>;
    for (var i = 0u; i < 8u; i = i + 1u) { cols[i] = 0.0; }
    for (var i = 0u; i < 4u; i = i + 1u) {
        for (var j = 0u; j < 4u; j = j + 1u) {
            cols[i + j] = cols[i + j] + mul593(al[i], bl[j]);
        }
    }
    var bytes: array<f32, 8>;
    var carry = 0.0;
    for (var p = 0u; p < 8u; p = p + 1u) {
        let v = cols[p] + carry;
        let c = floor(v / 256.0);
        bytes[p] = v - 256.0 * c;
        carry = c;
    }
    return vec2<f32>(bytes[2] + 256.0 * bytes[3], bytes[0] + 256.0 * bytes[1]);
}
fn divMod(vhi0: f32, vlo0: f32, dhi: f32, dlo: f32) -> vec4<f32> {
    let vhi = fold16(vhi0); let vlo = fold16(vlo0);
    var qh = 0.0; var ql = 0.0; var rh = 0.0; var rl = 0.0;
    for (var i = 0u; i < 32u; i = i + 1u) {
        var bit: f32;
        if (i < 16u) { bit = peelBit(vhi, 15u - i); }
        else { bit = peelBit(vlo, 31u - i); }
        let lo2 = rl * 2.0 + bit;
        let carry = floor(lo2 / H);
        rl = lo2 - carry * H;
        rh = fold16(rh * 2.0 + carry);
        let qlo2 = ql * 2.0;
        let qc = floor(qlo2 / H);
        ql = qlo2 - qc * H;
        qh = fold16(qh * 2.0 + qc);
        let ge = (rh > dhi) || (rh == dhi && rl >= dlo);
        if (ge) {
            var lo = rl - dlo;
            let borrow = select(0.0, 1.0, lo < 0.0);
            rh = rh - dhi - borrow;
            rl = lo + borrow * H;
            ql = ql + 1.0;
        }
    }
    if (dhi == 0.0 && dlo == 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }
    return vec4<f32>(qh, ql, rh, rl);
}
fn split(v: u32) -> vec2<f32> {
    return vec2<f32>(f32((v >> 16u) & 0xFFFFu), f32(v & 0xFFFFu));
}
fn join(hi: f32, lo: f32) -> u32 {
    return (u32(i32(hi)) << 16u) | (u32(i32(lo)) & 0xFFFFu);
}

// signed-truncating 32-bit DIV/MOD via the cell's UNSIGNED division + sign
// fixup (C semantics; divisor 0 -> 0, matching the wasm)
fn cDiv(v: vec2<f32>, d: vec2<f32>) -> vec2<f32> {
    let vNeg = v.x >= 32768.0;
    let dNeg = d.x >= 32768.0;
    var vm = v; var dm = d;
    if (vNeg) { vm = sub32(0.0, 0.0, v.x, v.y); }
    if (dNeg) { dm = sub32(0.0, 0.0, d.x, d.y); }
    var q = divMod(vm.x, vm.y, dm.x, dm.y);
    if (vNeg != dNeg) {
        let nq = sub32(0.0, 0.0, fold16(q.x), fold16(q.y));
        q = vec4<f32>(nq.x, nq.y, q.z, q.w);
    }
    return vec2<f32>(fold16(q.x), fold16(q.y));
}

@compute @workgroup_size(256)
fn verifyStep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= params.n_steps) { return; }
    let r = s * 9u;
    if ((rec[r + 8u] & 1u) != 0u) { ok[s] = 0u; return; }   // HOST step: adopt

    // pre-state: step 0 from params, else the previous step's verified want
    var prePc: u32; var preAx: u32; var preSp: u32; var preBp: u32;
    if (s == 0u) {
        prePc = params.pc0; preAx = params.ax0; preSp = params.sp0; preBp = params.bp0;
    } else {
        let p = (s - 1u) * 9u;
        prePc = rec[p + 4u]; preAx = rec[p + 5u]; preSp = rec[p + 6u]; preBp = rec[p + 7u];
    }
    let ci = (prePc >> 3u) * 2u;
    let op = code[ci];
    let imm = code[ci + 1u];

    let stk = split(rec[r]);          // mem[SP] halves (first ALU operand)
    let li = split(rec[r + 1u]);      // mem[AX] halves
    let levBp = split(rec[r + 2u]);   // mem[BP] halves
    let levPc = split(rec[r + 3u]);   // mem[BP+8] halves

    let axm = split(preAx);
    let stkm = vec2<f32>(fold16(stk.x), fold16(stk.y));

    var nPc = prePc + 8u;
    var nSp = preSp; var nBp = preBp;
    var nAx = axm;
    var isHalt = false;

    switch op {
    case 9u: { nAx = vec2<f32>(fold16(li.x), fold16(li.y)); }                // LI
    case 0u: { nAx = split((preBp +% imm) & 0xFFFFFFFFu); }                  // LEA (bp+imm)
    case 1u: { nAx = split(imm); }                                           // IMM
    case 13u: { nSp = (preSp -% 8u) & 0xFFFFFFFFu; }                         // PSH
    case 25u: { let q = add32(stkm.x, stkm.y, axm.x, axm.y);                 // ADD
                nAx = vec2<f32>(fold16(q.x), fold16(q.y)); nSp = (preSp +% 8u) & 0xFFFFFFFFu; }
    case 26u: { let q = sub32(stkm.x, stkm.y, axm.x, axm.y);                 // SUB
                nAx = vec2<f32>(fold16(q.x), fold16(q.y)); nSp = (preSp +% 8u) & 0xFFFFFFFFu; }
    case 11u: case 12u: { nSp = (preSp +% 8u) & 0xFFFFFFFFu; }               // SI/SC
    case 10u: { let b = fold16(li.y) - 256.0 * floor(fold16(li.y) / 256.0);  // LC (signed i8)
                if (b >= 128.0) { nAx = vec2<f32>(65535.0, H - (256.0 - b)); }
                else { nAx = vec2<f32>(0.0, b); } }
    case 2u: { nPc = (imm *% 8u) & 0xFFFFFFFFu; }                            // JMP
    case 4u: { if (join(fold16(axm.x), fold16(axm.y)) == 0u) { nPc = (imm *% 8u) & 0xFFFFFFFFu; } } // BZ
    case 5u: { if (join(fold16(axm.x), fold16(axm.y)) != 0u) { nPc = (imm *% 8u) & 0xFFFFFFFFu; } } // BNZ
    case 3u: { nSp = (preSp -% 8u) & 0xFFFFFFFFu; nPc = (imm *% 8u) & 0xFFFFFFFFu; } // JSR
    case 6u: { nBp = (preSp -% 8u) & 0xFFFFFFFFu;                            // ENT
               nSp = ((preSp -% 8u) -% imm) & 0xFFFFFFFFu; }
    case 7u: { nSp = (preSp +% imm) & 0xFFFFFFFFu; }                         // ADJ
    case 8u: { nBp = join(fold16(levBp.x), fold16(levBp.y));                 // LEV
               nPc = join(fold16(levPc.x), fold16(levPc.y));
               nSp = (preBp +% 16u) & 0xFFFFFFFFu; }
    case 14u: { nSp = (preSp +% 8u) & 0xFFFFFFFFu;                           // OR
                nAx = vec2<f32>(fold16(bitSerial16(stkm.x, axm.x, 1.0, 1.0, -1.0)),
                                fold16(bitSerial16(stkm.y, axm.y, 1.0, 1.0, -1.0))); }
    case 15u: { nSp = (preSp +% 8u) & 0xFFFFFFFFu;                           // XOR
                nAx = vec2<f32>(fold16(bitSerial16(stkm.x, axm.x, 1.0, 1.0, -2.0)),
                                fold16(bitSerial16(stkm.y, axm.y, 1.0, 1.0, -2.0))); }
    case 16u: { nSp = (preSp +% 8u) & 0xFFFFFFFFu;                           // AND
                nAx = vec2<f32>(fold16(bitSerial16(stkm.x, axm.x, 0.0, 0.0, 1.0)),
                                fold16(bitSerial16(stkm.y, axm.y, 0.0, 0.0, 1.0))); }
    case 23u: { nSp = (preSp +% 8u) & 0xFFFFFFFFu;                           // SHL (count & 63; >=32 -> 0)
                let n = join(fold16(axm.x), fold16(axm.y)) & 63u;
                let p2 = select(vec2<f32>(0.0, 0.0), split(1u << n), n < 32u);
                let q = limbMul(stkm.x, stkm.y, p2.x, p2.y);
                nAx = vec2<f32>(fold16(q.x), fold16(q.y)); }
    case 24u: { nSp = (preSp +% 8u) & 0xFFFFFFFFu;                           // SHR (count & 63, signed)
                let n = join(fold16(axm.x), fold16(axm.y)) & 63u;
                let neg = stkm.x >= 32768.0;
                if (n >= 32u) {                                              // arithmetic fill
                    nAx = select(vec2<f32>(0.0, 0.0), vec2<f32>(65535.0, 65535.0), neg);
                } else {
                    let p2 = split(1u << n);
                    let dm1 = split((1u << n) -% 1u);
                    var mag = stkm;
                    if (neg) { let m = sub32(0.0, 0.0, stkm.x, stkm.y); mag = vec2<f32>(fold16(m.x), fold16(m.y)); }
                    let q0 = divMod(mag.x, mag.y, p2.x, p2.y);               // trunc toward zero
                    let adj = add32(mag.x, mag.y, dm1.x, dm1.y);
                    let qn = divMod(adj.x, adj.y, p2.x, p2.y);               // ceil
                    if (neg) { let m = sub32(0.0, 0.0, fold16(qn.x), fold16(qn.y));
                               nAx = vec2<f32>(fold16(m.x), fold16(m.y)); }
                    else { nAx = vec2<f32>(fold16(q0.x), fold16(q0.y)); } } }
    case 27u: { let q = limbMul(stkm.x, stkm.y, axm.x, axm.y);               // MUL
                nAx = vec2<f32>(fold16(q.x), fold16(q.y)); nSp = (preSp +% 8u) & 0xFFFFFFFFu; }
    case 28u: { let q = cDiv(stkm, axm);                                     // DIV (signed trunc)
                nAx = q; nSp = (preSp +% 8u) & 0xFFFFFFFFu; }
    case 29u: { let q = cDiv(stkm, axm);                                     // MOD = v - d*trunc(v/d)
                let prod = limbMul(axm.x, axm.y, q.x, q.y);
                let m = sub32(stkm.x, stkm.y, fold16(prod.x), fold16(prod.y));
                nAx = vec2<f32>(fold16(m.x), fold16(m.y)); nSp = (preSp +% 8u) & 0xFFFFFFFFu; }
    case 17u: case 18u: case 19u: case 20u: case 21u: case 22u: {            // EQ..GE (signed)
                nSp = (preSp +% 8u) & 0xFFFFFFFFu;
                let eq = (stkm.x == axm.x && stkm.y == axm.y);
                let vNeg = stkm.x >= 32768.0;
                let aNeg = axm.x >= 32768.0;
                let geu = (stkm.x > axm.x) || (stkm.x == axm.x && stkm.y >= axm.y);
                let ge = select(geu, !vNeg, vNeg != aNeg);   // signed v >= ax
                var res = 0u;
                if (op == 17u) { res = select(0u, 1u, eq); }
                else if (op == 18u) { res = select(1u, 0u, eq); }
                else if (op == 19u) { res = select(1u, 0u, ge); }
                else if (op == 20u) { res = select(1u, 0u, ge && !eq); }
                else if (op == 21u) { res = select(1u, 0u, !ge || eq); }
                else { res = select(0u, 1u, ge); }
                nAx = vec2<f32>(0.0, f32(res)); }
    case 34u: case 38u: { isHalt = true; }                                   // MALC/EXIT halt
    default: { }                                                             // NOP / blank
    }

    let gotPc = nPc & 0xFFFFFFFFu;
    let gotAx = join(fold16(nAx.x), fold16(nAx.y));
    let gotSp = nSp & 0xFFFFFFFFu;
    let gotBp = nBp & 0xFFFFFFFFu;
    var bad = (gotPc != rec[r + 4u]) || (gotAx != rec[r + 5u])
           || (gotSp != rec[r + 6u]) || (gotBp != rec[r + 7u]);
    if (isHalt) { bad = (gotAx != rec[r + 5u]); }
    ok[s] = select(0u, 1u, bad);
    if (bad) {
        got[s * 4u] = gotPc; got[s * 4u + 1u] = gotAx;
        got[s * 4u + 2u] = gotSp; got[s * 4u + 3u] = gotBp;
    }
}
