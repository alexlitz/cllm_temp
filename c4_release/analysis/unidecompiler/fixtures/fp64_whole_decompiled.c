/* decompiled from c4 bytecode by analysis/decompiler/c4_decompiler.py */
int f3(int p0, int p1)
{
    return (p0 + p1);
}

int main()
{
    int v1;
    int v2;
    v2 = 0;
    (v1 = 0);
    while ((v1 < 10)) {
        v2 = (v2 + v1);
        (v1 = (v1 + 1));
    }
    return f3(v2, 5);
}

