int gcd(int a, int b) {
  int t;
  while (b != 0) {
    t = a % b;
    a = b;
    b = t;
  }
  return a;
}

int classify(int x) {
  if (x < 0) {
    return 0 - 1;
  } else {
    return x + 1;
  }
}

int sum_to(int n) {
  int i;
  int s;
  s = 0;
  i = 1;
  while (i <= n) {
    s = s + i;
    i = i + 1;
  }
  return gcd(s, classify(n));
}
