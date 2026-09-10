int gcd(int a, int b) {
  int t;
  while (b) {
    t = a % b;
    a = b;
    b = t;
  }
  return a;
}
int main() {
  printf("%d\n", gcd(48, 36));
  return 0;
}
