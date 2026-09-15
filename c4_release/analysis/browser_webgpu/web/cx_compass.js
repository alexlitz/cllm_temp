// cx_compass.js -- the fly's CENTRAL-COMPLEX heading compass as a ring attractor,
// ported byte-for-byte-in-dynamics from analysis/videos/cx_ring_attractor.py.
//
// The ring TOPOLOGY is REAL: it is loaded from web/cx_ring.json, which was
// exported from the FlyWire v783 connectome (47 EPG heading cells, ring order
// recovered from the connectivity via a spectral embedding of shared-partner
// similarity, recurrent-excitation kernel = the measured EPG-EPG similarity;
// 42 Delta7 global-inhibition cells + 42 PEN angular-velocity cells give the
// two extra ring-attractor terms). The rate dynamics below are the SAME update
// as `simulate_bump` in cx_ring_attractor.py:
//
//   dr/dt = (-r + relu(g_exc*Wn·r - g_inh*mean(r) + g_shift*turn*∂θr)) / tau
//
// HONEST: the compass is ANALOG -- the bump drifts and settles; it is NOT
// byte-exact camera control. It reads out `viewangle` = the circular-mean angle
// of the bump peak. For a FIXED angle the painted Doom pixels are byte-exact
// (that's the VM); the compass only CHOOSES the angle.

export class CXCompass {
  // ring: parsed web/cx_ring.json.  Params match simulate_bump() defaults.
  constructor(ring, {
    dt = 0.05, tau = 0.2, gExc = 1.4, gInh = 0.9, gShift = 6.0,
  } = {}) {
    this.n = ring.n;
    this.theta = Float64Array.from(ring.ring_theta);
    this.order = Int32Array.from(ring.order);
    this.Wn = ring.W_exc_norm;          // row-normalised n×n (JS scales by gExc)
    this.nDelta7 = ring.n_delta7;
    this.nPen = ring.n_pen;
    this.nTotal = ring.n_total;
    this.nEdges = ring.n_edges;
    this.dt = dt; this.tau = tau;
    this.gExc = gExc; this.gInh = gInh; this.gShift = gShift;

    const n = this.n;
    // inv[i] = position of neuron i within the ring order (argsort(order))
    const inv = new Int32Array(n);
    for (let p = 0; p < n; p++) inv[this.order[p]] = p;
    // ring-neighbour indices for the discrete ∂θ shift operator
    this.nxt = new Int32Array(n);
    this.prv = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const p = inv[i];
      this.nxt[i] = this.order[(p + 1) % n];
      this.prv[i] = this.order[(p - 1 + n) % n];
    }
    this.cx = new Float64Array(n);
    this.sx = new Float64Array(n);
    for (let i = 0; i < n; i++) { this.cx[i] = Math.cos(this.theta[i]); this.sx[i] = Math.sin(this.theta[i]); }

    this.reset();
  }

  // seed a single bump at angle 0 (matches simulate_bump's initial r).
  reset() {
    const n = this.n;
    this.r = new Float64Array(n);
    let mx = 0;
    for (let i = 0; i < n; i++) { this.r[i] = Math.exp(2.0 * Math.cos(this.theta[i] - 0.0)); if (this.r[i] > mx) mx = this.r[i]; }
    for (let i = 0; i < n; i++) this.r[i] /= mx;
    this.heading = this._readHeading();
  }

  // one Euler step of the ring-attractor rate dynamics under angular velocity `turn`.
  step(turn) {
    const n = this.n, r = this.r, Wn = this.Wn;
    // mean(r)
    let mean = 0; for (let i = 0; i < n; i++) mean += r[i]; mean /= n;
    const nr = new Float64Array(n);
    let mx = 0;
    for (let i = 0; i < n; i++) {
      // recurrent excitation g_exc * (Wn row · r)
      const row = Wn[i];
      let exc = 0;
      for (let j = 0; j < n; j++) exc += row[j] * r[j];
      exc *= this.gExc;
      const dtheta_r = r[this.nxt[i]] - r[this.prv[i]];       // discrete ∂θ
      let drive = exc - this.gInh * mean + this.gShift * turn * dtheta_r;
      if (drive < 0) drive = 0;                                // relu
      let v = r[i] + (this.dt / this.tau) * (-r[i] + drive);
      nr[i] = v;
      if (v > mx) mx = v;
    }
    if (mx > 0) for (let i = 0; i < n; i++) nr[i] /= mx;        // soft normalise
    this.r = nr;
    this.heading = this._readHeading();
    return this.heading;
  }

  // bump peak = circular mean angle of activity over ring angle -> [0, 2π).
  _readHeading() {
    const n = this.n, r = this.r;
    let sy = 0, sxx = 0;
    for (let i = 0; i < n; i++) { sy += r[i] * this.sx[i]; sxx += r[i] * this.cx[i]; }
    let a = Math.atan2(sy, sxx);
    if (a < 0) a += 2 * Math.PI;
    return a;
  }
}
