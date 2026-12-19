/* kernel_probe.c -- prints the soft Sqrt / Cos / Sin and a few integer idioms on fixed inputs, so the native gcc
 * build and the c4 bytecode on the reference VM can be diffed.  *[draft -- AI-written, pending review]*
 * Concatenated after softfloat.c + exp64.c + c4onnx.c (refvm05b.py --probe). */
int main(int argc, char **argv) {
  int i; int x; int *in;
  init_consts();
  in = malloc(4 * 16);
  in[0] = 1065353216; in[1] = 1073741824; in[2] = 1036831949; in[3] = 1149239296;  /* 1, 2, 0.1, 1000 */
  in[4] = 897988541; in[5] = 1078530011; in[6] = 1203982336; in[7] = 1290588778;    /* 1e-6, pi, 65536, 2.5e8 */
  printf("DIV %d %d %d %d\n", (0 - 7) / 2, (0 - 201) / 2, (0 - 7) % 3, (0 - 8) >> 1);
  i = 0;
  while (i < 8) {
    x = in[i];
    printf("K %d sqrt %d cos %d sin %d exp %d\n", i, f32_sqrt(x), f32_trig(x, 1), f32_trig(x, 0), exp32(x, EXP_T));
    i = i + 1;
  }
  return 0;
}
