// llmvm-qwen2.5-0.5b I/O build, TOOL-CALL mode C library (docs/IO_05B.md).
// Every open/read/close/printf call site is rewritten by c4_min/io05b_link.py into a stub
//   ENT 0; <OPEN|READ|CLOS|PRTF argc>; JSR __lib_tres (READ: __lib_tread(buf)); LEV
// The raw op's frame ends with TOOL_CALL; the runner performs the call (arguments read at
// SP+8.. from the memory the model's own tokens wrote) and appends the result as input-section
// rows: 4 bytes little-endian result, then (READ) the bytes read.  This library reads them back.

//@sec core
int __io_cur;
int __io_ready;

int __io_start() {
    if (__io_ready == 0) { __io_cur = 0x7E1DA7A0; __io_ready = 1; }
    return 0;
}

int __io_byte() {
    int i;
    __io_start();
    i = __io_cur;
    __io_cur = i + 1;
    return *(char *)(0xC00000 + i) & 255;
}

int __lib_tres() {
    int r;
    r = __io_byte();
    r = r + __io_byte() * 256;
    r = r + __io_byte() * 65536;
    r = r + __io_byte() * 16777216;
    return r;
}

int __lib_tread(char *buf) {
    int r; int k;
    r = __lib_tres();
    k = 0;
    while (k < r) { *(buf + k) = __io_byte(); k = k + 1; }
    return r;
}

//@sec getchar
int __lib_tgetchar() {
    char *b;
    b = (char *)0xD00010;
    if (read(0, b, 1) < 1) return 0 - 1;
    return *b & 255;
}

//@sec putchar
int __lib_tputchar(int c) { printf("%c", c & 255); return c & 255; }
