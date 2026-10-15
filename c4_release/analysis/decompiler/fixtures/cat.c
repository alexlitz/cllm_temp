/* cat — copy stdin to stdout byte-by-byte (the classic stdin-path program).
 * c4-subset C: output via printf("%c") -> PRTF, input via read(0,&b,1) -> READ.
 */
int main(int argc, char **argv)
{
    char b;
    int n;
    while (1) {
        n = read(0, &b, 1);
        if (n <= 0) { return 0; }
        printf("%c", b & 255);
    }
    return 0;
}
