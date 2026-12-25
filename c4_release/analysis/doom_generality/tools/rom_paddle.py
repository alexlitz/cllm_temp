#!/usr/bin/env python3
"""A small CHIP-8 assembler and the ROM of chip8.c (`paddle8`: a paddle game with keys 4 / 6 / 5), emitting the
ROM loader into the C source between the markers /*ROM_BEGIN*/ .. /*ROM_END/* as `m[addr] = 0xNN;` statements.
*[draft -- AI-written, pending review]*

    python analysis/doom_generality/tools/rom_paddle.py analysis/doom_generality/src/chip8.c
"""
import re
import sys
from pathlib import Path

FONT = [0xF0, 0x90, 0x90, 0x90, 0xF0, 0x20, 0x60, 0x20, 0x20, 0x70, 0xF0, 0x10, 0xF0, 0x80, 0xF0, 0xF0, 0x10, 0xF0,
        0x10, 0xF0, 0x90, 0x90, 0xF0, 0x10, 0x10, 0xF0, 0x80, 0xF0, 0x10, 0xF0, 0xF0, 0x80, 0xF0, 0x10, 0xF0, 0xF0,
        0x80, 0x90, 0xF0, 0x10, 0x10, 0xF0, 0xF0, 0x10, 0xF0, 0x10, 0xF0, 0xF0, 0x90, 0xF0, 0x90, 0xF0, 0xF0, 0x90,
        0xF0, 0x10, 0xF0, 0xF0, 0x80, 0x80, 0xF0, 0xF0, 0x80, 0xF0, 0x80, 0xF0]

# the program: (mnemonic, operands); labels are 'name:' at the line start; '.' directives: .word/.byte data
PROGRAM = r"""
        LD V0, 30        ; ball x
        LD V1, 10        ; ball y
        LD V2, 1         ; dx
        LD V3, 1         ; dy
        LD V4, 24        ; paddle x (12 wide)
        LD V5, 0         ; score (paddle hits)
        LD V6, 30        ; paddle y
        LD V7, 5
        LD V7, K         ; wait for key 5: launch
main:   CLS
        ADD V0, V2       ; move the ball
        ADD V1, V3
        SE V0, 0
        JP chkx2
        LD V2, 1
chkx2:  SE V0, 60
        JP chky1
        LD V2, 255       ; dx = -1
chky1:  SE V1, 0
        JP chky2
        LD V3, 1
chky2:  SE V1, 27
        JP paddle
        ; the ball reaches the paddle line: overlap test x in [px, px + 8]
        LD V8, V0
        SUB V8, V4       ; V8 = x - px ; VF = 1 if x >= px
        SE VF, 0
        JP over
        LD V9, V4
        ADD V9, 8
        LD V8, V0
        SUBN V8, V9      ; V8 = (px + 8) - x ; VF = 1 if x <= px + 8
        SE VF, 0
        JP over
        LD V3, 255       ; bounce up
        ADD V5, 1
paddle: LD V8, 4
        SKNP V8
        ADD V4, 255      ; key 4: paddle left
        LD V8, 6
        SKNP V8
        ADD V4, 1        ; key 6: paddle right
        SE V4, 255
        JP cl2
        LD V4, 0
cl2:    SE V4, 52
        JP cl3
        LD V4, 52
cl3:    LD I, ball
        DRW V0, V1, 4
        LD I, paddle_spr
        DRW V4, V6, 2
        CALL show5
        LD V9, 1
        LD DT, V9        ; one move per display frame
wait:   LD V9, DT
        SE V9, 0
        JP wait
        JP main
over:   CLS
        CALL show5       ; the score stays on screen
        LD V7, 5
        LD V7, K         ; key 5 restarts
        JP 0x200
show5:  LD VA, V5        ; the score as two decimal digits, by repeated subtraction (FX65 would reload V0..Vx)
        LD VB, 0         ; tens
        LD VC, 10
tloop:  LD V8, VA
        SUB V8, VC       ; V8 = VA - 10 ; VF = 1 if VA >= 10
        SE VF, 0
        JP tdec
        LD V9, 26
        LD V7, 1
        LD F, VB
        DRW V9, V7, 5
        ADD V9, 5
        LD F, VA
        DRW V9, V7, 5
        RET
tdec:   LD VA, V8
        ADD VB, 1
        JP tloop
ball:   .byte 0xF0 0xF0 0xF0 0xF0
paddle_spr: .byte 0xFF 0xF0
"""

R = {f"V{i}": i for i in range(16)} | {"VF": 15, "VA": 10, "VB": 11, "VC": 12}


def reg(tok):
    tok = tok.strip().upper()
    if tok in R:
        return R[tok]
    raise SystemExit("not a register: " + tok)


def imm(tok):
    return int(tok.strip(), 0) & 0xFFF


def assemble(src, base=0x200):
    lines = [ln.split(";")[0].strip() for ln in src.strip().splitlines()]
    lines = [ln for ln in lines if ln]
    labels, items = {}, []
    addr = base
    for ln in lines:
        while True:
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", ln)
            if not m:
                break
            labels[m.group(1)] = addr
            ln = m.group(2)
        if not ln:
            continue
        parts = ln.split(None, 1)
        op = parts[0].upper()
        args = [a.strip() for a in parts[1].split(",")] if len(parts) > 1 else []
        if op.startswith("."):
            args = parts[1].split()
        items.append((addr, op, args, ln))
        addr += 2 if not op.startswith(".") else len(args)
    out = bytearray()

    def W(w):
        out.extend([w >> 8, w & 255])

    for a, op, args, ln in items:
        if op == ".BYTE":
            out.extend(int(x, 0) & 255 for x in args)
            continue
        assert a == base + len(out), (ln, hex(a), hex(base + len(out)))
        if op == "CLS":
            W(0x00E0)
        elif op == "RET":
            W(0x00EE)
        elif op == "JP":
            W(0x1000 | (labels[args[0]] if args[0] in labels else imm(args[0])))
        elif op == "CALL":
            W(0x2000 | labels[args[0]])
        elif op == "SE" and args[0].upper() in R and args[1].upper() in R:
            W(0x5000 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "SE":
            W(0x3000 | reg(args[0]) << 8 | int(args[1], 0))
        elif op == "SNE" and args[1].upper() in R:
            W(0x9000 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "SNE":
            W(0x4000 | reg(args[0]) << 8 | int(args[1], 0))
        elif op == "LD" and args[0].upper() == "I":
            W(0xA000 | (labels[args[1]] if args[1] in labels else imm(args[1])))
        elif op == "LD" and args[0].upper() in R and args[1].upper() == "K":
            W(0xF00A | reg(args[0]) << 8)
        elif op == "LD" and args[0].upper() in R and args[1].upper() == "DT":
            W(0xF007 | reg(args[0]) << 8)
        elif op == "LD" and args[0].upper() == "DT":
            W(0xF015 | reg(args[1]) << 8)
        elif op == "LD" and args[0].upper() == "ST":
            W(0xF018 | reg(args[1]) << 8)
        elif op == "LD" and args[0].upper() == "F":
            W(0xF029 | reg(args[1]) << 8)
        elif op == "LD" and args[1].upper() == "[I]":       # LD Vx, [I]
            W(0xF065 | reg(args[0]) << 8)
        elif op == "LD" and args[0].upper() == "[I]":       # LD [I], Vx
            W(0xF055 | reg(args[1]) << 8)
        elif op == "LD" and args[0].upper() in R and args[1].upper() in R:
            W(0x8000 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "LD":
            W(0x6000 | reg(args[0]) << 8 | int(args[1], 0))
        elif op == "ADD" and args[0].upper() == "I":
            W(0xF01E | reg(args[1]) << 8)
        elif op == "ADD" and args[1].upper() in R:
            W(0x8004 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "ADD":
            W(0x7000 | reg(args[0]) << 8 | int(args[1], 0))
        elif op == "SUB":
            W(0x8005 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "SUBN":
            W(0x8007 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "OR":
            W(0x8001 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "AND":
            W(0x8002 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "XOR":
            W(0x8003 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "SHR":
            W(0x8006 | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "SHL":
            W(0x800E | reg(args[0]) << 8 | reg(args[1]) << 4)
        elif op == "RND":
            W(0xC000 | reg(args[0]) << 8 | int(args[1], 0))
        elif op == "DRW":
            W(0xD000 | reg(args[0]) << 8 | reg(args[1]) << 4 | int(args[2], 0))
        elif op == "SKP":
            W(0xE09E | reg(args[0]) << 8)
        elif op == "SKNP":
            W(0xE0A1 | reg(args[0]) << 8)
        elif op == "BCD":
            W(0xF033 | reg(args[0]) << 8)
        else:
            raise SystemExit("unknown: " + ln)
    return bytes(out), labels


def main():
    src = Path(sys.argv[1])
    rom, labels = assemble(PROGRAM)
    data = bytearray(0x200)
    for i, b in enumerate(FONT):
        data[0x50 + i] = b
    data += rom
    lines = ["/*ROM_BEGIN*/ /* generated by tools/rom_paddle.py: the CHIP-8 font at 0x50 and the paddle8 ROM at 0x200 "
             f"({len(rom)} bytes) */"]
    for a, b in enumerate(data):
        if b:
            lines.append(f"    m[{a}] = 0x{b:02x};")
    lines.append("/*ROM_END*/")
    s = src.read_text()
    s = re.sub(r"/\*ROM_BEGIN\*/.*?/\*ROM_END\*/", lambda m: "\n".join(lines), s, flags=re.S)
    src.write_text(s)
    listing = [f"{a:03X}: {rom[2 * i]:02X}{rom[2 * i + 1]:02X}" for i, a in enumerate(range(0x200, 0x200 + len(rom), 2))]
    print(f"rom {len(rom)} bytes, labels {dict((k, hex(v)) for k, v in labels.items())}")
    print(" ".join(listing))


if __name__ == "__main__":
    main()
