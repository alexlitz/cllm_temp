int gcd(int a, int b) {
  int t;
  while (b) {
    t = a % b;
    a = b;
    b = t;
  }
  return a;
}
int fact(int n) {
  int r;
  r = 1;
  while (n > 1) { r = r * n; n = n - 1; }
  return r;
}
int classify(int x) {
  if (x < 0) { return 0 - 1; }
  if (x == 0) { return 0; }
  return 1;
}
int main() {
  int i;
  i = 2;
  while (i <= 4) {
    printf("%d %d %d\n", gcd(i * 12, 18), fact(i), classify(i - 3));
    i = i + 1;
  }
  return 0;
}
