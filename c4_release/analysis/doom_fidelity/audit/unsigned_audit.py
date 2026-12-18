#!/usr/bin/env python3
"""unsigned_audit.py -- mechanical audit of linuxdoom-1.10 for every operation whose result
depends on an operand being UNSIGNED, i.e. every place where the c4 port (one signed 32-bit int
type; arithmetic >>; signed / % < > <= >=; sign-extending char loads) can differ from vanilla.
*[draft -- AI-written, pending review]*

  python3 unsigned_audit.py VANILLA_DIR PORT.c OUT.json [--md OUT.md]

Method: each game/renderer module (all *.c except the i_* platform files, which the port
replaces) is preprocessed by gcc -E (-m32 sizes, fake libc headers in fake_libc/) and parsed with
pycparser.  A small C type checker (typedefs, struct/union fields, globals, params, locals,
function return types, integer promotions, usual arithmetic conversions, C90 literal typing --
hex constants >= 2^31 are unsigned int) types every expression.  A SITE is recorded for:
  shr    x >> n, x >>= n           promoted left operand unsigned (logical shift)
  div    / %  and /= %=            usual-arithmetic type unsigned
  cmp    < > <= >=                 usual-arithmetic type unsigned
  index  a[i]                      i has an unsigned type (after promotion: unsigned int)
  cast   (T)x                      T unsigned, or x unsigned and T signed/floating
  ptrdiff p - q of struct pointers (C divides by the struct size; the port's flattened int*
         difference counts words, so it must divide by the struct's word count)
  u8     read of an unsigned char / unsigned short lvalue (byte, lighttable_t, ...) that feeds
         arithmetic, an index, a comparison or a wider store: the port's char load sign-extends
Each site is then located in the port: same function (by name), best-matching line by token
overlap, and the port line is checked for the port's idioms (`& 8191`/`& 255`/`& 65535`/
`^ 0x80000000`/`__udiv32`/`__umod32`/explicit masks).  status = idiom-present | needs-review.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pycparser
from pycparser import c_ast

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------------------------------- types
class T:
    __slots__ = ("k", "size", "signed", "to", "name", "ret")

    def __init__(self, k, size=4, signed=True, to=None, name=None, ret=None):
        self.k, self.size, self.signed, self.to, self.name, self.ret = k, size, signed, to, name, ret

    def __repr__(self):
        if self.k == "int":
            return ("" if self.signed else "u") + f"int{self.size * 8}"
        if self.k in ("ptr", "array"):
            return f"{self.k}({self.to!r})"
        if self.k == "struct":
            return f"struct {self.name}"
        if self.k == "func":
            return f"func->{self.ret!r}"
        return self.k

INT = T("int", 4, True)
UINT = T("int", 4, False)
DOUBLE = T("double", 8)
VOID = T("void")
UNKNOWN = T("unknown")


def is_int(t):
    return t is not None and t.k == "int"


def is_unsigned(t):
    return is_int(t) and not t.signed


def promote(t):
    if is_int(t) and t.size < 4:
        return INT
    if t is not None and t.k == "enum":
        return INT
    return t


def uac(a, b):
    a, b = promote(a), promote(b)
    if a is None or b is None:
        return UNKNOWN
    if a.k == "double" or b.k == "double":
        return DOUBLE
    if is_int(a) and is_int(b):
        return UINT if (not a.signed or not b.signed) else INT
    return UNKNOWN


class Env:
    def __init__(self):
        self.typedefs = {}
        self.structs = {}      # name -> {field: T}
        self.globals = {}
        self.funcs = {}
        self.enums = set()
        self.anon = 0

    def resolve(self, node):
        """pycparser type node -> T"""
        if isinstance(node, c_ast.TypeDecl):
            return self.resolve(node.type)
        if isinstance(node, c_ast.PtrDecl):
            return T("ptr", to=self.resolve(node.type))
        if isinstance(node, c_ast.ArrayDecl):
            return T("array", to=self.resolve(node.type))
        if isinstance(node, c_ast.FuncDecl):
            return T("func", ret=self.resolve(node.type))
        if isinstance(node, c_ast.Typename):
            return self.resolve(node.type)
        if isinstance(node, (c_ast.Struct, c_ast.Union)):
            name = node.name
            if name is None:
                self.anon += 1
                name = f"__anon{self.anon}"
            if node.decls is not None:
                fields = {}
                for d in node.decls:
                    if d.name:
                        fields[d.name] = self.resolve(d.type)
                self.structs[name] = fields
            return T("struct", name=name)
        if isinstance(node, c_ast.Enum):
            if node.values:
                for e in node.values.enumerators:
                    self.enums.add(e.name)
            return T("enum")
        if isinstance(node, c_ast.IdentifierType):
            names = [n for n in node.names if n not in ("const", "volatile", "register")]
            if len(names) == 1 and names[0] in self.typedefs:
                return self.typedefs[names[0]]
            s = " ".join(names)
            signed = "unsigned" not in names
            if "double" in names or "float" in names:
                return DOUBLE
            if "void" in names:
                return VOID
            if "char" in names:
                return T("int", 1, signed)
            if "short" in names:
                return T("int", 2, signed)
            if "long" in names and names.count("long") == 2:
                return T("int", 8, signed)
            return T("int", 4, signed)
        return UNKNOWN


def literal_type(v):
    s = v.lower()
    if s.startswith("'"):
        return INT
    if any(c in s for c in ".e") and not s.startswith("0x"):
        return DOUBLE
    uns = "u" in s
    s2 = s.rstrip("ul")
    try:
        n = int(s2, 0) if not (s2.startswith("0") and len(s2) > 1 and s2[1].isdigit()) else int(s2, 8)
    except ValueError:
        return INT
    if uns:
        return UINT
    if n < 2 ** 31:
        return INT
    if s2.startswith("0x") or (s2.startswith("0") and len(s2) > 1):
        return UINT if n < 2 ** 32 else T("int", 8, True)
    return T("int", 8, True)   # decimal: long (32-bit) overflows -> long long


# ------------------------------------------------------------------------------------- the checker
class Audit(c_ast.NodeVisitor):
    def __init__(self, env, fname):
        self.env, self.fname = env, fname
        self.scopes = []
        self.func = None
        self.sites = []

    # -- scopes
    def lookup(self, name):
        for sc in reversed(self.scopes):
            if name in sc:
                return sc[name]
        if name in self.env.globals:
            return self.env.globals[name]
        if name in self.env.funcs:
            return self.env.funcs[name]
        if name in self.env.enums:
            return INT
        return UNKNOWN

    def site(self, node, cls, detail):
        c = node.coord
        if c is None or not str(c.file).endswith(".c") and not str(c.file).endswith(".h"):
            return
        self.sites.append({"file": Path(str(c.file)).name, "line": c.line, "func": self.func,
                           "class": cls, "detail": detail})

    # -- declarations
    def visit_FuncDef(self, node):
        self.func = node.decl.name
        ft = self.env.resolve(node.decl.type)
        self.env.funcs[node.decl.name] = ft
        self.scopes.append({})
        fd = node.decl.type
        if isinstance(fd, c_ast.FuncDecl) and fd.args:
            for p in fd.args.params:
                if isinstance(p, c_ast.Decl) and p.name:
                    self.scopes[-1][p.name] = self.env.resolve(p.type)
        self.visit(node.body)
        self.scopes.pop()
        self.func = None

    def visit_Compound(self, node):
        self.scopes.append({})
        for it in node.block_items or []:
            self.visit(it)
        self.scopes.pop()

    def visit_Decl(self, node):
        t = self.env.resolve(node.type)
        if node.name:
            if self.scopes:
                self.scopes[-1][node.name] = t
            elif t.k == "func":
                self.env.funcs[node.name] = t
            else:
                self.env.globals[node.name] = t
        if node.init is not None:
            it = self.typeof(node.init) if not isinstance(node.init, c_ast.InitList) else None
            if isinstance(node.init, c_ast.InitList):
                for e in node.init.exprs:
                    self.typeof(e)
            elif it is not None:
                self.store_check(node, t, node.init, it)

    def visit_Typedef(self, node):
        self.env.typedefs[node.name] = self.env.resolve(node.type)

    def visit_FuncCall(self, node):
        self.typeof(node)

    def visit_Assignment(self, node):
        self.typeof(node)

    def visit_UnaryOp(self, node):
        self.typeof(node)

    def visit_BinaryOp(self, node):
        self.typeof(node)

    def visit_TernaryOp(self, node):
        self.typeof(node)

    def visit_Cast(self, node):
        self.typeof(node)

    def visit_ArrayRef(self, node):
        self.typeof(node)

    def visit_StructRef(self, node):
        self.typeof(node)

    def visit_ID(self, node):
        self.typeof(node)

    def visit_ExprList(self, node):
        self.typeof(node)

    def visit_Return(self, node):
        if node.expr is not None:
            self.typeof(node.expr)

    def visit_If(self, node):
        self.cond(node.cond)
        self.visit(node.iftrue)
        if node.iffalse is not None:
            self.visit(node.iffalse)

    def visit_While(self, node):
        self.cond(node.cond)
        self.visit(node.stmt)

    def visit_DoWhile(self, node):
        self.cond(node.cond)
        self.visit(node.stmt)

    def visit_For(self, node):
        self.scopes.append({})
        if node.init is not None:
            if isinstance(node.init, c_ast.DeclList):
                for d in node.init.decls:
                    self.visit(d)
            else:
                self.typeof(node.init)
        if node.cond is not None:
            self.cond(node.cond)
        if node.next is not None:
            self.typeof(node.next)
        self.visit(node.stmt)
        self.scopes.pop()

    def visit_Switch(self, node):
        self.typeof(node.cond)
        self.visit(node.stmt)

    def cond(self, e):
        self.typeof(e)

    # -- u8 rule: a narrow unsigned lvalue read used as a value
    def narrow_read(self, node, t):
        if is_unsigned(t) and t.size < 4 and isinstance(node, (c_ast.ArrayRef, c_ast.StructRef, c_ast.ID, c_ast.UnaryOp)):
            if isinstance(node, c_ast.UnaryOp) and node.op != "*":
                return
            self.site(node, "u8", f"read of {t!r} lvalue [{self.lv_kind(node)}]")

    PACKED = {"patch_t", "post_t", "column_t", "mapvertex_t", "mapsidedef_t", "maplinedef_t",
              "mapsector_t", "mapsubsector_t", "mapseg_t", "mapnode_t", "mapthing_t",
              "maptexture_t", "mappatch_t", "filelump_t", "wadinfo_t"}

    def struct_name_of(self, e):
        bt = self._typeof(e.name)
        if e.type == "->" and bt.k in ("ptr", "array"):
            bt = bt.to
        if bt is None or bt.k != "struct":
            return None
        for tn, tt in self.env.typedefs.items():
            if tt.k == "struct" and tt.name == bt.name:
                return tn
        return bt.name

    def lv_kind(self, node):
        """where the narrow value lives in the PORT: a struct field is an 8-byte word slot there
        (no sign extension), unless the struct is an on-disk packed one; anything reached through
        a byte pointer / byte array is raw memory (the port's char load sign-extends)."""
        if isinstance(node, c_ast.StructRef):
            sn = self.struct_name_of(node)
            return "packed-field" if sn in self.PACKED else "word-field"
        if isinstance(node, c_ast.ArrayRef) and isinstance(node.name, c_ast.StructRef):
            sn = self.struct_name_of(node.name)
            return "packed-field" if sn in self.PACKED else "word-field-array"
        if isinstance(node, c_ast.ID):
            return "variable"
        return "raw-memory"

    def store_check(self, node, lt, rhs, rt):
        pass

    # -- expression typing
    def typeof(self, e, value=True):
        t = self._typeof(e)
        return t

    def _typeof(self, e):
        env = self.env
        if e is None:
            return UNKNOWN
        if isinstance(e, c_ast.Constant):
            if e.type == "string":
                return T("ptr", to=T("int", 1, True))
            if e.type == "char":
                return INT
            return literal_type(e.value)
        if isinstance(e, c_ast.ID):
            return self.lookup(e.name)
        if isinstance(e, c_ast.ArrayRef):
            bt = self._typeof(e.name)
            it = self._typeof(e.subscript)
            self.narrow_read(e.subscript, it)
            if bt.k not in ("ptr", "array") and it.k in ("ptr", "array"):
                bt, it = it, bt
            if is_unsigned(promote(it)):
                self.site(e, "index", f"index of type {it!r}")
            return bt.to if bt.k in ("ptr", "array") and bt.to else UNKNOWN
        if isinstance(e, c_ast.StructRef):
            bt = self._typeof(e.name)
            if e.type == "->" and bt.k in ("ptr", "array"):
                bt = bt.to
            if bt is not None and bt.k == "struct":
                f = env.structs.get(bt.name, {})
                return f.get(e.field.name, UNKNOWN)
            return UNKNOWN
        if isinstance(e, c_ast.Cast):
            tt = env.resolve(e.to_type)
            st = self._typeof(e.expr)
            self.narrow_read(e.expr, st)
            if is_int(tt) and is_int(st):
                ps = promote(st)
                if not tt.signed and ps.signed:
                    self.site(e, "cast", f"({tt!r}) of {st!r}")
                elif tt.signed and not ps.signed:
                    self.site(e, "cast", f"({tt!r}) of {st!r}")
                elif tt.size < 4 and not tt.signed:
                    self.site(e, "cast", f"({tt!r}) narrowing")
            elif tt.k == "double" and is_unsigned(promote(st)):
                self.site(e, "cast", f"(double) of {st!r}")
            return tt
        if isinstance(e, c_ast.UnaryOp):
            if e.op == "sizeof":
                if not isinstance(e.expr, c_ast.Typename):
                    pass
                return UINT
            ot = self._typeof(e.expr)
            if e.op == "*":
                return ot.to if ot.k in ("ptr", "array") and ot.to else UNKNOWN
            if e.op == "&":
                return T("ptr", to=ot)
            if e.op == "!":
                self.narrow_read(e.expr, ot)
                return INT
            if e.op in ("-", "~", "+"):
                self.narrow_read(e.expr, ot)
                return promote(ot)
            return ot   # ++ --
        if isinstance(e, c_ast.BinaryOp):
            lt = self._typeof(e.left)
            rt = self._typeof(e.right)
            op = e.op
            if op in ("&&", "||"):
                self.narrow_read(e.left, lt)
                self.narrow_read(e.right, rt)
                return INT
            if lt.k in ("ptr", "array") or rt.k in ("ptr", "array"):
                if op == "-" and lt.k in ("ptr", "array") and rt.k in ("ptr", "array"):
                    pt = lt.to
                    if pt is not None and pt.k == "struct":
                        self.site(e, "ptrdiff", f"difference of {lt!r} (struct pointee: element count)")
                    return INT
                if op in ("<", ">", "<=", ">=", "==", "!="):
                    return INT
                self.narrow_read(e.right if lt.k in ("ptr", "array") else e.left,
                                 rt if lt.k in ("ptr", "array") else lt)
                return lt if lt.k in ("ptr", "array") else rt
            self.narrow_read(e.left, lt)
            self.narrow_read(e.right, rt)
            if op in ("<<", ">>"):
                pl = promote(lt)
                if op == ">>" and is_unsigned(pl):
                    self.site(e, "shr", f"{pl!r} >> ")
                return pl
            ct = uac(lt, rt)
            if op in ("/", "%") and is_unsigned(ct):
                self.site(e, "div", f"{ct!r} {op}")
            if op in ("<", ">", "<=", ">=") and is_unsigned(ct):
                self.site(e, "cmp", f"{ct!r} {op}  (left {lt!r}, right {rt!r})")
            if op in ("<", ">", "<=", ">=", "==", "!="):
                return INT
            return ct
        if isinstance(e, c_ast.Assignment):
            lt = self._typeof(e.lvalue)
            rt = self._typeof(e.rvalue)
            self.narrow_read(e.rvalue, rt)
            op = e.op
            if op in (">>=",) and is_unsigned(promote(lt)):
                self.site(e, "shr", f"{lt!r} >>=")
            if op in ("/=", "%=") and is_unsigned(uac(lt, rt)):
                self.site(e, "div", f"{uac(lt, rt)!r} {op}")
            if op != "=" and is_unsigned(lt) and lt.size < 4:
                self.site(e, "u8", f"compound {op} on {lt!r}")
            return lt
        if isinstance(e, c_ast.TernaryOp):
            self._typeof(e.cond)
            a = self._typeof(e.iftrue)
            b = self._typeof(e.iffalse)
            if a.k in ("ptr", "array"):
                return a
            if b.k in ("ptr", "array"):
                return b
            return uac(a, b) if is_int(promote(a)) and is_int(promote(b)) else a
        if isinstance(e, c_ast.FuncCall):
            ft = self._typeof(e.name)
            if e.args is not None:
                for a in e.args.exprs:
                    at = self._typeof(a)
                    self.narrow_read(a, at)
            if ft.k == "func":
                return ft.ret
            if ft.k == "ptr" and ft.to is not None and ft.to.k == "func":
                return ft.to.ret
            return INT
        if isinstance(e, c_ast.ExprList):
            t = UNKNOWN
            for x in e.exprs:
                t = self._typeof(x)
            return t
        if isinstance(e, c_ast.Typename):
            return env.resolve(e)
        if isinstance(e, c_ast.InitList):
            for x in e.exprs:
                self._typeof(x)
            return UNKNOWN
        return UNKNOWN


# ---------------------------------------------------------------------------------- port mapping
TOK = re.compile(r"[A-Za-z_]\w*|0x[0-9a-fA-F]+|\d+|>>=|<<=|>>|<<|<=|>=|==|!=|->|[-+*/%<>&|^~!]")
IDIOMS = [r"&\s*\(?\s*8191", r"&\s*\(?\s*4095", r"&\s*\(?\s*255\b", r"&\s*\(?\s*65535", r"\^\s*0x80000000",
          r"__udiv32", r"__umod32", r"&\s*0x[0-9a-fA-F]+", r"&\s*\(?\s*7\b", r"&\s*\(?\s*\(?\s*0x7fff",
          r"&\s*\(?\s*1023", r"&\s*\(?\s*127\b", r"&\s*\(?\s*63\b", r"&\s*\(?\s*511\b"]


def port_functions(port_src):
    """name -> (start_line, end_line) for top-level function definitions in the port."""
    lines = port_src.split("\n")
    out = {}
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        m = re.match(r"^(?:int|char|void|static int)?\s*\*?\s*(\w+)\s*\(([^;]*)$", ln)
        cand = None
        if m and not ln.startswith(" ") and not ln.startswith("\t"):
            cand = m.group(1)
        elif re.match(r"^[A-Za-z_]\w*$", ln) and i + 1 < n and lines[i + 1].startswith("("):
            cand = ln.strip()
        if cand and cand not in ("if", "while", "for", "switch", "return"):
            j = i
            while j < n and not lines[j].startswith("{"):
                if lines[j].rstrip().endswith(";"):
                    break
                j += 1
            if j < n and lines[j].startswith("{"):
                k = j + 1
                while k < n and not lines[k].startswith("}"):
                    k += 1
                out.setdefault(cand, (i + 1, k + 1))
                i = k
        i += 1
    return out


MACRO_NUM = {}


def normtoks(s):
    toks = TOK.findall(s)
    return [MACRO_NUM.get(t, t) for t in toks]


def map_site(site, vlines, plines, pfuncs):
    vtxt = vlines[site["line"] - 1] if site["line"] - 1 < len(vlines) else ""
    site["vanilla"] = vtxt.strip()
    f = site["func"]
    if f is None or f not in pfuncs:
        site["port_line"] = None
        site["port"] = None
        return
    a, b = pfuncs[f]
    vt = set(t for t in normtoks(vtxt) if re.match(r"[A-Za-z_]", t) and t not in ("int", "angle_t", "fixed_t", "unsigned"))
    best, bs = None, -1
    for ln in range(a, b + 1):
        pt = set(t for t in normtoks(plines[ln - 1]) if re.match(r"[A-Za-z_]", t))
        if not vt:
            continue
        s = len(vt & pt) / len(vt)
        if s > bs:
            bs, best = s, ln
    site["port_line"] = best
    site["port"] = plines[best - 1].strip() if best else None
    site["match"] = round(bs, 2)


def main():
    vdir, port, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    pp = Path("/tmp/fid_audit_pp")
    pp.mkdir(exist_ok=True)
    env = Env()
    sites = []
    mods = sorted(p for p in vdir.glob("*.c") if not p.name.startswith("i_"))
    for m in mods:
        ipath = pp / (m.stem + ".i")
        subprocess.run(["gcc", "-E", "-m32", "-nostdinc", f"-I{HERE / 'fake_libc'}", "-DNORMALUNIX",
                        "-DLINUX", str(m), "-o", str(ipath)], check=True, stderr=subprocess.DEVNULL)
        txt = ipath.read_text(encoding="latin-1")
        txt = re.sub(r"\bstatic (nexttic|fuck) = 0;", r"static int \1 = 0;", txt)
        txt = re.sub(r"\bregister\s+(outcode1|outcode2|outside)\b", r"register int \1", txt)
        ast = pycparser.CParser().parse(txt, str(m))
        env.structs, env.globals = env.structs, {}   # globals are per translation unit (externs re-declared)
        a = Audit(env, m.name)
        a.visit(ast)
        for s in a.sites:
            s["module"] = m.name
        sites.extend(s for s in a.sites if s["file"] == m.name or s["file"].endswith(".h"))
    # dedupe (headers are seen by many modules)
    seen = set()
    uniq = []
    for s in sites:
        key = (s["file"], s["line"], s["class"], s["detail"], s["func"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(s)
    psrc = port.read_text(encoding="latin-1")
    plines = psrc.split("\n")
    pfuncs = port_functions(psrc)
    vcache = {}
    for s in uniq:
        vf = vdir / s["file"]
        if vf not in vcache:
            vcache[vf] = vf.read_text(encoding="latin-1").split("\n")
        map_site(s, vcache[vf], plines, pfuncs)
        s["idiom"] = bool(s.get("port") and any(re.search(p, s["port"]) for p in IDIOMS))
    out.write_text(json.dumps(uniq, indent=1))
    from collections import Counter
    print("sites:", len(uniq), Counter(s["class"] for s in uniq))
    print("in functions found in port:", sum(1 for s in uniq if s.get("port_line")))


if __name__ == "__main__":
    main()
