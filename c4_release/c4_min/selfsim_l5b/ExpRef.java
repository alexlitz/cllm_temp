// ExpRef.java -- writes (arg, StrictMath.exp(arg)) pairs, little-endian, to stdout.
// mode 64: binary64 args; mode 32: binary32 args x, result (float)StrictMath.exp((double)x).
import java.io.*; import java.nio.*;
public class ExpRef {
  public static void main(String[] a) throws Exception {
    int mode = Integer.parseInt(a[0]); long n = Long.parseLong(a[1]);
    if (mode == 3232) {   // exhaustive binary32: every bit pattern in [a[1], a[2])
      long lo = Long.parseLong(a[1]), hi = Long.parseLong(a[2]);
      BufferedOutputStream o = new BufferedOutputStream(System.out, 1 << 22);
      ByteBuffer b = ByteBuffer.allocate(8 << 16).order(ByteOrder.LITTLE_ENDIAN);
      for (long u = lo; u < hi; u++) {
        float f = Float.intBitsToFloat((int) u);
        b.putInt((int) u); b.putFloat((float) StrictMath.exp((double) f));
        if (!b.hasRemaining()) { o.write(b.array(), 0, b.position()); b.clear(); }
      }
      o.write(b.array(), 0, b.position()); o.flush(); return;
    }
    long s = 0x243F6A8885A308D3L;
    BufferedOutputStream out = new BufferedOutputStream(System.out, 1 << 20);
    ByteBuffer bb = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
    for (long i = 0; i < n; i++) {
      s ^= s << 13; s ^= s >>> 7; s ^= s << 17;
      long r = s; int k = (int) Long.remainderUnsigned(r >>> 40, 8);
      double u = (r & 0xFFFFFFFFFFL) / (double) (1L << 40);
      double x;
      switch (k) {
        case 0: x = -750.0 + 1461.0 * u; break;
        case 1: x = -40.0 + 80.0 * u; break;
        case 2: x = -1.1 + 2.2 * u; break;
        case 3: x = (u - 0.5) * 1e-8; break;
        case 4: x = Double.longBitsToDouble(r); break;
        case 5: x = Math.rint((u - 0.5) * 3000) * 0.34657359027997264 + (u - 0.5) * 1e-12; break;
        case 6: x = -800.0 * u; break;
        default: x = -2000.0 + 4000.0 * u * u; break;
      }
      bb.clear();
      if (mode == 64) { bb.putDouble(x); bb.putDouble(StrictMath.exp(x)); out.write(bb.array(), 0, 16); }
      else { float f = (float) x; bb.putFloat(f); bb.putFloat((float) StrictMath.exp((double) f)); out.write(bb.array(), 0, 8); }
    }
    out.flush();
  }
}
