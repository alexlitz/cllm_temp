/* a module that exercises transpile.c's textual lowering:
   a for-loop (lowered to while), a block comment (stripped),
   and a #define (inlined). */
#define STEP 2

int poly(int n) {
  int s;
  int i;
  s = 0;
  for (i = 0; i < n; i = i + STEP) {
    s = s + i * i;
  }
  return s;
}
