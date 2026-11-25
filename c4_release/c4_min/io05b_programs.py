"""I/O gate programs for the 0.5B I/O build (docs/IO_05B.md).

Each entry: name -> dict(src, stdin (bytes), blocks (neural: how stdin is split into
deliveries; the last block ends with EOF), files (tool mode)).  Sources are valid both in the
c4 subset compiled by compiler32 and in gcc (-std=gnu89), so stdout and exit status are also
checked against gcc.
"""
from __future__ import annotations

PRINT = {
    "hello": dict(src='int main() { printf("hello, world\\n"); return 0; }'),
    "print_ints": dict(src='''int main() { int i; i = 0 - 1;
  while (i < 2) { printf("%d,", i * 1000 - 7); i = i + 1; }
  printf("|%d|%u|%x|%X\\n", 0 - 2147483647 - 1, 4294967295, 48879, 3054);
  return 7; }'''),
    "print_chars": dict(src='''int main() { int c; c = 65;
  while (c < 91) { putchar(c); c = c + 1; } putchar(10);
  printf("%c%c%c %s %s|%%\\n", 'o', 'k', 33, "str", "");
  return c; }'''),
    "print_loop_sum": dict(src='''int main() { int i; int s; i = 1; s = 0;
  while (i <= 5) { s = s + i * i; printf("%d ", s); i = i + 1; }
  printf("\\n"); return s; }'''),
    "print_widths": dict(src='''int main() {
  printf("[%5d][%-5d][%05d][%.3d][%3c][%-3c]\\n", 42, 42, 42, 7, 'x', 'y');
  printf("[%-8X][%08x][%-4s][%.2s][%5d]\\n", 255, 3054, "cd", "efgh", 0 - 15);
  return 0; }'''),
    "print_strings": dict(src='''char *g;
int main() { char *p; int n;
  g = "global string";
  p = malloc(8); p[0] = 'h'; p[1] = 'e'; p[2] = 'a'; p[3] = 'p'; p[4] = 0;
  n = printf("%s / %s\\n", g, p);
  printf("n=%d\\n", n); return n; }'''),
}

STDIN = {
    "echo": dict(src='''int main() { int c; int n; n = 0; c = getchar();
  while (c != 0 - 1) { putchar(c); n = n + 1; c = getchar(); }
  return n; }''', stdin=b"echo me\n"),
    "upper": dict(src='''int main() { int c; c = getchar();
  while (c != 0 - 1) { if (c >= 97 && c <= 122) c = c - 32; putchar(c); c = getchar(); }
  return 0; }''', stdin=b"Mixed Case 123\n"),
    "sum_numbers": dict(src='''int main() { int c; int v; int s; int any; s = 0; v = 0; any = 0;
  c = getchar();
  while (c != 0 - 1) {
    if (c >= 48 && c <= 57) { v = v * 10 + c - 48; any = 1; }
    else { if (any) { s = s + v; } v = 0; any = 0; }
    c = getchar(); }
  if (any) s = s + v;
  printf("sum=%d\\n", s); return s; }''', stdin=b"12 30 7\n100\n"),
    "read_buffer": dict(src='''int main() { char *buf; int n; int i;
  buf = malloc(64);
  n = read(0, buf, 64);
  i = n;
  while (i > 0) { i = i - 1; putchar(buf[i]); }
  putchar(10); return n; }''', stdin=b"stressed"),
    "count_lines": dict(src='''int main() { int c; int lines; int chars; lines = 0; chars = 0; c = getchar();
  while (c != 0 - 1) { chars = chars + 1; if (c == 10) lines = lines + 1; c = getchar(); }
  printf("%d %d\\n", lines, chars); return lines; }''', stdin=b"a\nbb\n\nccc\n"),
    "interactive": dict(src='''int main() { int c; int t; t = 0; c = getchar();
  while (c != 0 - 1) { if (c == 10) { printf("<%d>", t); t = 0; } else t = t + c - 48; c = getchar(); }
  return t; }''', stdin=b"12\n345\n6\n", blocks=[b"12\n", b"345\n", b"6\n"]),
}

TOOL = {
    "tool_hello": dict(src='int main() { printf("tool %s %d\\n", "call", 42); return 3; }'),
    "tool_cat_file": dict(src='''int main() { int fd; int n; char *buf; int i;
  buf = malloc(64);
  fd = open("notes.txt", 0);
  n = read(fd, buf, 64);
  i = 0; while (i < n) { putchar(buf[i]); i = i + 1; }
  close(fd);
  printf("[%d bytes, fd %d]\\n", n, fd); return n; }''', files={"notes.txt": b"line one\nline two\n"}),
    "tool_missing": dict(src='''int main() { int fd; fd = open("nope.txt", 0);
  printf("fd=%d\\n", fd); return 0 - fd; }''', files={}),
    "tool_stdin": dict(src='''int main() { int c; int n; n = 0; c = getchar();
  while (c != 0 - 1) { n = n + 1; c = getchar(); }
  printf("%d\\n", n); return n; }''', stdin=b"abc"),
}

ARGV = {
    "argv_echo": dict(src='''int main(int argc, char **argv) { int i; i = 1;
  while (i < argc) { printf("%s;", argv[i]); i = i + 1; }
  return argc; }''', argv=[b"prog", b"ab", b"c d"]),
}

SETS = {"print": PRINT, "stdin": STDIN, "tool": TOOL, "argv": ARGV}
