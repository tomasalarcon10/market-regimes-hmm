// JavaScript twin of src/regimes.py: HMM forward filter, nearest-centroid assignment for k-means and Wasserstein k-means,
// backtest and statistics. Checked against Python by tests/parity_test.js.
(function () {
  function filterProbs(p, x) {
    const { pi, A, mu, var: v } = p, out = [];
    let a = pi.slice();
    for (let t = 0; t < x.length; t++) {
      const y = x[t] * 100;
      if (t > 0) { const b = [0, 0, 0]; for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) b[j] += a[i] * A[i][j]; a = b; }
      for (let j = 0; j < 3; j++) a[j] = a[j] * Math.exp(-0.5 * (y - mu[j]) ** 2 / v[j]) / Math.sqrt(2 * Math.PI * v[j]);
      const s = a[0] + a[1] + a[2];
      a = a.map(z => z / s);
      out.push(a);
    }
    return out;
  }
  function nearest(f, C) {
    let best = 0, bd = Infinity;
    C.forEach((c, k) => { let d = 0; for (let i = 0; i < c.length; i++) d += (f[i] - c[i]) ** 2; if (d < bd) { bd = d; best = k; } });
    return best;
  }
  // regimes for every out-of-sample day, by method
  function regimes(D, method) {
    const years = D.dates.map(s => +s.slice(0, 4)), out = [], probs = [];
    const ys = Object.keys(D.params[method]).map(Number).sort((a, b) => a - b);
    for (const y of ys) {
      const idx = []; years.forEach((v, i) => { if (v === y) idx.push(i); });
      if (!idx.length) continue;
      const p = D.params[method][String(y)];
      if (method === "hmm") {
        const f = filterProbs(p, D.r.slice(0, idx[idx.length - 1] + 1));
        idx.forEach(i => { const q = f[i]; probs.push(q); out.push(q.indexOf(Math.max(...q))); });
      } else if (method === "km") {
        idx.forEach(i => out.push(nearest([D.ret21[i], D.vol21[i], D.dd[i]].map((z, j) => (z - p.mean[j]) / p.sd[j]), p.C)));
      } else {
        idx.forEach(i => out.push(nearest(D.r.slice(i - D.win + 1, i + 1).sort((a, b) => a - b), p)));
      }
    }
    return { regime: out, probs };
  }
  function backtest(rs, regime, alloc, cost = 0.0005) {
    let eq = 1, wPrev = null; const out = [], ws = [];
    for (let t = 0; t < rs.length; t++) {
      const w = t > 0 ? alloc[regime[t - 1]] : alloc[regime[0]];
      const c = wPrev !== null ? cost * Math.abs(w - wPrev) : 0;
      eq *= 1 + w * rs[t] - c;
      out.push(eq); ws.push(w); wPrev = w;
    }
    return { eq: out, ws };
  }
  function stats(eq, ws, dpy = 252) {
    const rets = eq.map((e, i) => e / (i ? eq[i - 1] : 1) - 1);
    const n = rets.length, yrs = n / dpy, mean = rets.reduce((s, x) => s + x, 0) / n;
    const sd = Math.sqrt(rets.reduce((s, x) => s + (x - mean) ** 2, 0) / n);
    let peak = -Infinity, mdd = 0;
    eq.forEach(e => { peak = Math.max(peak, e); mdd = Math.min(mdd, e / peak - 1); });
    const cagr = Math.pow(eq[n - 1], 1 / yrs) - 1;
    let sw = 0; for (let i = 1; i < ws.length; i++) if (Math.abs(ws[i] - ws[i - 1]) > 1e-12) sw++;
    return { cagr, vol: sd * Math.sqrt(dpy), sharpe: sd > 0 ? mean / sd * Math.sqrt(dpy) : 0, max_dd: mdd, calmar: mdd < 0 ? cagr / -mdd : null,
      avg_weight: ws.reduce((s, x) => s + x, 0) / ws.length, switches_per_year: sw / yrs, final: eq[n - 1] };
  }
  (typeof window !== "undefined" ? window : globalThis).RG = { filterProbs, regimes, backtest, stats, nearest };
})();
