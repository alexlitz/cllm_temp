"""DoomIO's printf formatter, copied verbatim from analysis/speculation_all/doom/vendor/run_machine.py (_format)."""
MASK = 0xFFFFFFFF


def _sx(v):
    return v - (1 << 32) if v & 0x80000000 else v


def doom_format(fmt, args, rd_str):
    """The oracle's printf (flags/width/precision/length, %d %u %x %c %s %p %%)."""
    out = bytearray()
    ai = 0
    i = 0
    n = len(fmt)
    while i < n:
        c = fmt[i]
        if c != 0x25:
            out.append(c)
            i += 1
            continue
        i += 1
        spec = bytearray(b"%")
        while i < n and fmt[i] in b"-+ 0#":
            spec.append(fmt[i])
            i += 1
        while i < n and 0x30 <= fmt[i] <= 0x39:
            spec.append(fmt[i])
            i += 1
        if i < n and fmt[i] == 0x2E:
            spec.append(fmt[i])
            i += 1
            while i < n and 0x30 <= fmt[i] <= 0x39:
                spec.append(fmt[i])
                i += 1
        while i < n and fmt[i] in b"lhLqjzt":
            i += 1
        if i >= n:
            break
        conv = fmt[i]
        i += 1
        s = spec.decode("latin-1")
        if conv == 0x25:
            out.append(0x25)
            continue
        a = args[ai] if ai < len(args) else 0
        ai += 1
        if conv in (0x64, 0x69):
            out += ((s + "d") % _sx(a)).encode("latin-1")
        elif conv == 0x75:
            out += ((s + "d") % (a & MASK)).encode("latin-1")
        elif conv in (0x78, 0x58):
            out += ((s + chr(conv)) % (a & MASK)).encode("latin-1")
        elif conv == 0x63:
            out.append(a & 0xFF)
        elif conv == 0x70:
            out += ("0x%x" % (a & MASK)).encode("latin-1")
        elif conv == 0x73:
            out += ((s + "s") % rd_str(a)).encode("latin-1")
        else:
            out.append(0x25)
            out.append(conv)
    return bytes(out)
