// app/engine.js against src/regimes.py (outputs/parity_cases.json), then the built page in Chromium.
const fs = require("fs"), path = require("path");
const root = path.resolve(__dirname, "..");
eval(fs.readFileSync(path.join(root, "app/engine.js"), "utf8"));
const RG = globalThis.RG;
const D = JSON.parse(fs.readFileSync(path.join(root, "outputs/app_data.json"), "utf8"));
const P = JSON.parse(fs.readFileSync(path.join(root, "outputs/parity_cases.json"), "utf8"));
let n = 0, bad = 0, worst = 0;
const oos = D.dates.map((s, i) => +s.slice(0, 4) >= D.first_oos ? i : -1).filter(i => i >= 0);
const RS = oos.map(i => Math.expm1(D.r[i]));
const R = {};
for (const m of ["hmm", "km", "wk"]) {
  R[m] = RG.regimes(D, m);
  const want = P.regimes[m];
  want.forEach((v, i) => { n++; if (R[m].regime[i] !== v) { bad++; if (bad < 6) console.log("regime mismatch", m, i, R[m].regime[i], v); } });
}
P.prob_hmm.forEach((q, j) => q.forEach((v, k) => { n++; const d = Math.abs(R.hmm.probs[j * P.prob_stride][k] - v); worst = Math.max(worst, d); if (d > 1e-9) bad++; }));
P.backtests.forEach(c => {
  const b = RG.backtest(RS, R[c.method].regime, c.alloc, c.cost), s = RG.stats(b.eq, b.ws);
  for (const [k, v] of Object.entries(c.stats)) {
    n++;
    if (v === null) { if (s[k] !== null) bad++; continue; }
    const d = Math.abs(s[k] - v) / Math.max(1, Math.abs(v)); worst = Math.max(worst, d);
    if (d > 1e-9) { bad++; if (bad < 6) console.log("stat mismatch", c.method, c.alloc, k, s[k], v); }
  }
});
console.log(`engine parity: ${oos.length} days x 3 methods of regimes, HMM probabilities, ${P.backtests.length} backtests; ${n} values, worst gap ${worst.toExponential(2)}, ${bad} mismatches`);
(async () => {
  const { chromium } = require("playwright");
  const b = await chromium.launch(process.env.BP ? { executablePath: process.env.BP } : {});
  const p = await b.newPage({ viewport: { width: 1500, height: 1000 } });
  const errs = []; p.on("pageerror", e => errs.push(String(e)));
  if (process.env.PLOTLY_JS) await p.route(/cdnjs/, r => r.fulfill({ path: process.env.PLOTLY_JS, contentType: "text/javascript" }));
  await p.goto("file://" + path.join(root, "outputs/regimes.html"));
  await p.waitForTimeout(1500);
  await p.click('#meth button[data-m="wk"]');
  await p.$eval("#a1", e => { e.value = 1; e.dispatchEvent(new Event("input")); });
  await p.waitForTimeout(300);
  const shown = await p.$eval("#s_cagr", e => e.textContent);
  const bt = RG.backtest(RS, R.wk.regime, [1, 1, 0], 0.0005), want = (RG.stats(bt.eq, bt.ws).cagr * 100).toFixed(1) + "%";
  console.log(`browser: WK-means with 1/1/0 shows CAGR ${shown}, engine ${want}; ${errs.length} page errors`);
  await b.close();
  const ok = bad === 0 && shown === want && errs.length === 0;
  console.log(ok ? "PASS" : "FAIL"); process.exit(ok ? 0 : 1);
})();
