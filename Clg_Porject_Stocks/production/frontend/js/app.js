/* NIFTY Research Desk: page logic. Data comes from the backend (see js/api.js). */
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const pc = (x, d = 1) => (x * 100).toFixed(d) + '%', sg = x => (x >= 0 ? '+' : '') + pc(x), cl = x => x >= 0 ? 'up' : 'dn';
const inr = x => '₹' + x.toLocaleString('en-IN', { maximumFractionDigits: 1 });
const day = (iso, o = { day: 'numeric', month: 'short', year: 'numeric' }) => new Date(iso + 'T00:00:00').toLocaleDateString('en-IN', o);
const stamp = iso => new Date(iso).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false });
const fail = (el, e) => { el.innerHTML = `<div class="err"><b>Can’t load this data.</b><br>${e.status === 503 ? 'The server is still starting. Try again in a few seconds.' : 'Check that the backend is running: <code>uvicorn app.main:app</code> from the backend folder.'}<br><small>${esc(e.message)}</small></div>`; };
const NAMES_ = ['Bullish Trend', 'Bearish Crash', 'Sideways Chop', 'Volatile Pullback'];
const RC = ['var(--up)', 'var(--dn)', 'var(--mut)', 'var(--am)'];
const RD = ['Prices are above their long-term average and most stocks are rising.', 'A severe fall: almost every stock is below its average. Rare.', 'Small gains with no clear direction and calmer swings.', 'The market is dipping and fewer than half of stocks are above their 50-day average.'];

/* ---------- Stock Ranking ---------- */
const K = ['r1', 'r5', 'r20', 's20', 's50', 'v20', 'atr', 'rsi', 'vr'];
const L = { r1: '1-day return', r5: '5-day return', r20: '20-day return', s20: 'Close vs SMA20', s50: 'Close vs SMA50', v20: '20-day volatility', atr: 'ATR14 / close', rsi: 'RSI 14', vr: 'Volume / avg 20' };
let RK = null, H = 5, sel = null, Q = '', SEC = 'All', st = {};
function spark(p, w = 96, h = 26) {
  const a = Math.min(...p), b = Math.max(...p);
  const pts = p.map((v, i) => (i / (p.length - 1) * w).toFixed(1) + ',' + (h - 2 - (v - a) / (b - a || 1) * (h - 4)).toFixed(1)).join(' ');
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><polyline points="${pts}" fill="none" stroke="var(--${p[p.length - 1] >= p[0] ? 'up' : 'dn'})" stroke-width="1.6"/></svg>`;
}
const z = (r, k) => (r[k] - st[k][0]) / st[k][1];
async function loadRanking() {
  try {
    RK = await api.ranking(H);
    K.forEach(k => { const v = RK.rows.map(r => r[k]), m = v.reduce((a, b) => a + b) / v.length; st[k] = [m, Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length) || 1]; });
    const keep = sel && RK.rows.find(r => r.symbol === sel.symbol); sel = keep || RK.rows[0];
    const secs = [...new Set(RK.rows.map(r => r.sector))].sort();
    if ($('#sec').options.length !== secs.length + 1) $('#sec').innerHTML = '<option>All</option>' + secs.map(s => `<option>${esc(s)}</option>`).join('');
    const m = RK.model;
    $('#rnote').innerHTML = m.placeholder
      ? 'Scores come from a simple factor formula, not a trained model. Run <code>python -m scripts.train_ranker</code> in the backend folder (it also runs automatically on first start) and reload.'
      : `Model: ${esc(m.name)}, trained ${esc((m.trained_at || '').slice(0, 10))}. Test rank correlation for ${H}-day return: ${m.metrics['Y_return' + (H === 5 ? '5' : '20D')].rank_ic_test.toFixed(3)} (0 means no skill).`;
    drawTable();
  } catch (e) { fail($('#tb').closest('.tw'), e); }
}
function drawTable() {
  const rows = RK.rows.filter(r => (SEC === 'All' || r.sector === SEC) && (r.symbol + r.name).toLowerCase().includes(Q));
  $('#tb').innerHTML = rows.map(r => {
    const w = Math.min(60, Math.abs(r.score) * 22);
    return `<tr class="c ${r.symbol === sel.symbol ? 'sel' : ''}" tabindex="0" data-s="${esc(r.symbol)}"><td class="mut">${r.rank}</td><td><b>${esc(r.symbol)}</b><br><small>${esc(r.name)}</small></td><td>${r.close.toLocaleString('en-IN')}</td><td>${spark(r.spark)}</td><td><span class="sb" style="width:${w}px;background:var(--${cl(r.score)})"></span> ${r.score.toFixed(2)}</td><td class="${cl(r.exp_return)}">${sg(r.exp_return)}</td><td>${pc(r.exp_vol, 2)}</td></tr>`;
  }).join('') || '<tr><td colspan="7" class="mut">No stocks match. Clear the search or choose All sectors.</td></tr>';
  detail();
}
function detail() {
  const r = sel;
  $('#det').innerHTML = `<h2>${esc(r.symbol)}</h2><div class="mut">${esc(r.name)} · ${esc(r.sector)}</div><div style="font:600 28px Newsreader,serif;margin:8px 0 0">${inr(r.close)} <span class="${cl(r.r1)}" style="font:500 15px 'Instrument Sans'">${sg(r.r1)}</span></div>${spark(r.spark, 300, 60)}<p style="margin:10px 0 2px"><b>Rank ${r.rank} of ${RK.rows.length}</b> on the ${H}-day view</p><small>Each bar shows how far a feature sits from the all-stock average, in standard deviations.</small>${K.map(k => {
    const v = Math.max(-2.5, Math.min(2.5, z(r, k))), p = Math.abs(v) / 2.5 * 50, raw = k === 'rsi' ? r[k].toFixed(0) : k === 'vr' ? r[k].toFixed(2) + '×' : sg(r[k]);
    return `<div class="z"><span>${L[k]}</span><div class="zt"><i style="${v >= 0 ? 'left:50%' : 'right:50%'};width:${p}%"></i></div><span class="mut" style="text-align:right">${raw}</span></div>`;
  }).join('')}`;
}
$('#tb').onclick = e => { const t = e.target.closest('tr.c'); if (t) { sel = RK.rows.find(r => r.symbol === t.dataset.s); drawTable(); } };
$('#tb').onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); e.target.click(); } };
$('#q').oninput = e => { Q = e.target.value.toLowerCase(); if (RK) drawTable(); };
$('#sec').onchange = e => { SEC = e.target.value; if (RK) drawTable(); };
document.querySelectorAll('.seg button').forEach(b => b.onclick = () => { H = +b.dataset.h; document.querySelectorAll('.seg button').forEach(x => x.setAttribute('aria-pressed', x === b)); loadRanking(); });

/* ---------- Regime Detection ---------- */
let RGD = null;
async function loadRegime() {
  try {
    RGD = await api.regime(); const c = RGD.current;
    $('#sdr').innerHTML = `<span class="dot" style="background:${RC[c.code]}"></span>${esc(c.regime)}`;
    $('#sdb').textContent = `${c.stocks_above} of ${c.stocks_total} stocks above 50-day average`;
    const probsHtml = c.probs ? `<div class="pb"><small>Model confidence (Gaussian mixture, from your notebook)</small><div class="pbar" role="img" aria-label="${RGD.names.map((n, i) => n + ' ' + pc(c.probs[i], 0)).join(', ')}">${c.probs.map((p, i) => p > 0.004 ? `<span style="width:${p * 100}%;background:${RC[i]}"></span>` : '').join('')}</div><small>${RGD.names.map((n, i) => ({ n, p: c.probs[i], i })).filter(x => x.p >= 0.01).sort((x, y) => y.p - x.p).map(x => `<span class="dot" style="background:${RC[x.i]};width:9px;height:9px"></span>${esc(x.n)} ${pc(x.p, 0)}`).join(' &nbsp; ')}</small></div>` : '';
    $('#rbody').innerHTML = `<div class="panel"><div class="rh"><div><small>Market today</small><div class="big"><span class="dot" style="background:${RC[c.code]}"></span>${esc(c.regime)}</div></div><div class="mut" style="max-width:52ch">${RD[c.code]} In this regime since ${day(c.since, { day: 'numeric', month: 'short' })}.</div></div>
      <div class="kp">${[['Stocks above 50-day avg', `${c.stocks_above} of ${c.stocks_total}`], ['Index 20-day return', sg(c.ret20)], ['Distance from 200-day avg', sg(c.dist200)]].map(x => `<div><small>${x[0]}</small><b>${x[1]}</b></div>`).join('')}</div>${probsHtml}</div>
      <div id="stk">${stockPanel()}</div>
      <div class="panel" style="margin-top:16px"><h2>Regimes through time</h2><small>${RGD.source === 'nifty' ? 'NIFTY 50 index' : 'Equal-weight index of the stocks, rebased to 10,000'}. Colour shows the regime on each day. Hover to read a date.</small>
      <div class="lg">${RGD.names.map((n, i) => `<span><i style="background:${RC[i]}"></i>${n}</span>`).join('')}</div><div id="rhov" style="min-height:22px;font-size:14px"></div><div id="rc"></div></div>
      <div class="panel" style="margin-top:16px"><h2>What each regime looks like</h2><div class="tw"><table class="lf"><thead><tr><th>Regime</th><th>Days</th><th>Index 20-day return</th><th>Distance from 200-day avg</th><th>Stocks above 50-day avg</th><th>Avg next 20-day return</th></tr></thead><tbody>${RGD.table.map(t => `<tr><td style="text-align:left"><span class="dot" style="background:${RC[t.code]}"></span>${esc(t.regime)}</td><td>${t.days}</td><td class="${cl(t.ret20)}">${sg(t.ret20)}</td><td class="${cl(t.dist200)}">${sg(t.dist200)}</td><td>${pc(t.breadth, 0)}</td><td class="${cl(t.fwd20 || 0)}">${t.fwd20 == null ? '—' : sg(t.fwd20)}</td></tr>`).join('')}</tbody></table></div>
      <div class="note warn">Averages describe the past and the crash group is only a few weeks of data, so it is a small sample. The regime gives context; it is not a buy or sell signal.</div>
      <small>${RGD.source === 'nifty' ? 'Uses the NIFTY 50 index synced from Yahoo Finance (^NSEI).' : 'The NIFTY index file has not been synced yet, so an equal-weight index of the stocks stands in for it. It switches to the real index after the next sync.'} K-Means is fitted on days up to a fixed training date so labels do not change as new days arrive.</small></div>`;
    drawRegimeChart(); bindStocks();
  } catch (e) { fail($('#rbody'), e); $('#sdr').textContent = 'Unavailable'; }
}
/* Stocks by regime: which stocks are Bullish Trend, Bearish Crash, Sideways Chop or Volatile Pullback */
const SO = { 0: 0, 2: 1, 3: 2, 1: 3 }, SORDER = [0, 2, 3, 1];
let SF = 'all', SS = ['code', 1];
const SR_CONFIRM = () => RGD.stocks.confirm_days || 3;
function stockRows() {
  const [k, d] = SS, val = r => k === 'code' ? SO[r.code] * 1e3 - r.ret20 : r[k];
  return RGD.stocks.rows.filter(r => SF === 'all' || r.code === +SF).sort((a, b) => { const x = val(a), y = val(b); return (x > y ? 1 : x < y ? -1 : 0) * d; })
    .map(r => `<tr><td style="text-align:left"><b>${esc(r.symbol)}</b><br><small>${esc(r.name)}</small></td><td style="text-align:left">${esc(r.sector)}</td>
      <td style="text-align:left;white-space:nowrap"><span class="dot" style="background:${RC[r.code]}"></span>${esc(r.regime)}${r.pending ? `<br><small>today’s reading: ${esc(RGD.names[r.raw_code])} (needs ${SR_CONFIRM()} days to confirm)</small>` : ''}</td>
      <td>${r.days} days<br><small>since ${day(r.since, { day: 'numeric', month: 'short' })}</small></td><td>${inr(r.close)}</td>
      <td class="${cl(r.ret1d)}">${sg(r.ret1d)}</td><td class="${cl(r.ret20)}">${sg(r.ret20)}</td><td class="${cl(r.dist200)}">${sg(r.dist200)}</td><td>${pc(r.vol, 0)}</td>
      <td>${r.prev_code == null ? '—' : r.changed ? `<span class="dot" style="background:${RC[r.prev_code]};width:9px;height:9px"></span>${esc(RGD.names[r.prev_code])}` : '<small>same</small>'}</td></tr>`).join('');
}
function stockPanel() {
  const SR = RGD.stocks; if (!SR) return '';
  const th = (key, label) => `<th scope="col"><button class="th" data-s="${key}">${label}${SS[0] === key ? (SS[1] > 0 ? ' ▲' : ' ▼') : ''}</button></th>`;
  return `<div class="panel" style="margin-top:16px"><h2>Stocks by regime</h2>
    <small>Each stock is placed in one of the four regimes with the same method as the market, using its own price, volatility and trend (data to ${day(SR.asof)}). Click a box to filter; click a heading to sort.</small>
    <div class="rcards"><button class="rcard" data-k="all" aria-pressed="${SF === 'all'}"><b>${SR.rows.length}</b><small>All stocks</small></button>${SORDER.map(k => { const t = SR.summary.find(x => x.code === k); return `<button class="rcard" data-k="${k}" aria-pressed="${SF === String(k)}"><b style="color:${RC[k]}">${t.now}</b><small><span class="dot" style="background:${RC[k]};width:9px;height:9px"></span>${esc(NAMES_[k])}</small></button>`; }).join('')}</div>
    <div class="tw"><table class="lf"><thead><tr>${th('symbol', 'Stock')}<th scope="col">Sector</th>${th('code', 'Regime today')}${th('days', 'In regime for')}${th('close', 'Close')}${th('ret1d', '1-day')}${th('ret20', '20-day')}${th('dist200', 'vs 200-day avg')}${th('vol', 'Volatility')}<th scope="col">20 days ago</th></tr></thead><tbody>${stockRows() || '<tr><td colspan="10" class="mut">No stocks in this regime today.</td></tr>'}</tbody></table></div>
    <h3 style="margin:18px 0 6px;font-size:16px">What each regime means for a stock (all stocks, all days)</h3>
    <div class="tw"><table class="lf"><thead><tr><th>Regime</th><th>Stock-days</th><th>Avg 20-day return</th><th>Avg vs 200-day avg</th><th>Avg volatility</th><th>Avg next 20-day return</th></tr></thead><tbody>${SR.summary.map(t => `<tr><td style="text-align:left"><span class="dot" style="background:${RC[t.code]}"></span>${esc(t.regime)}</td><td>${t.stock_days.toLocaleString('en-IN')}</td><td class="${cl(t.ret20)}">${sg(t.ret20)}</td><td class="${cl(t.dist200)}">${sg(t.dist200)}</td><td>${pc(t.vol, 0)}</td><td class="${cl(t.fwd20 || 0)}">${t.fwd20 == null ? '—' : sg(t.fwd20)}</td></tr>`).join('')}</tbody></table></div>
    <div class="note warn">A regime describes where a stock is now, from its last 20 to 200 days. It is not a forecast: in the past, stocks labelled Bearish Crash often bounced afterwards, and that group is a small sample dominated by the March 2020 fall. “Sideways Chop” is the calmest group, so it can still be mildly rising. Use it as context, not as a buy or sell signal.</div>
    <small>Stock regimes are fitted once on days up to ${esc(SR.train_end)}, so a stock only changes regime when its own data changes. A new regime must hold for ${SR.confirm_days || 3} days in a row before a stock switches, so labels do not flicker from day to day.</small></div>`;
}
function refreshStocks() { $('#stk').innerHTML = stockPanel(); bindStocks(); }
function bindStocks() {
  document.querySelectorAll('.rcard').forEach(b => b.onclick = () => { SF = b.dataset.k; refreshStocks(); });
  document.querySelectorAll('.th').forEach(b => b.onclick = () => { SS = SS[0] === b.dataset.s ? [SS[0], -SS[1]] : [b.dataset.s, b.dataset.s === 'symbol' ? 1 : -1]; refreshStocks(); });
}
function drawRegimeChart() {
  const S = RGD.series, n = S.index.length, W = 900, Hh = 230, P = 8, lo = Math.log(Math.min(...S.index)), hi = Math.log(Math.max(...S.index));
  const X = i => P + i / (n - 1) * (W - 2 * P), Y = v => Hh - 26 - (Math.log(v) - lo) / (hi - lo) * (Hh - 44);
  let s = `<svg class="ch" viewBox="0 0 ${W} ${Hh}" role="img" aria-label="Index coloured by market regime">`, i = 0;
  while (i < n - 1) {
    let j = i + 1; while (j < n - 1 && S.regime[j + 1] === S.regime[i + 1]) j++;
    const r = S.regime[i + 1], pts = []; for (let k = i; k <= j; k++) pts.push(X(k).toFixed(1) + ',' + Y(S.index[k]).toFixed(1));
    s += `<polyline points="${pts.join(' ')}" fill="none" stroke="${RC[r]}" stroke-width="2"/><rect x="${X(i)}" y="${Hh - 16}" width="${Math.max(1, X(j) - X(i))}" height="12" fill="${RC[r]}"/>`; i = j;
  }
  s += `<line id="hl" y1="0" y2="${Hh - 4}" stroke="var(--ink)" style="display:none"/>`;
  const seen = new Set(); S.dates.forEach((d, k) => { const y = +d.slice(0, 4); if (y % 2 === 0 && !seen.has(y) && k > 0) { seen.add(y); s += `<text x="${X(k)}" y="${Hh - 26}" font-size="11" fill="var(--mut)">${y}</text>`; } });
  s += `<rect id="ov" x="0" y="0" width="${W}" height="${Hh}" fill="transparent"/></svg>`; $('#rc').innerHTML = s;
  const ov = $('#ov'); ov.onmousemove = ov.ontouchmove = e => {
    const b = ov.getBoundingClientRect(), c = e.touches ? e.touches[0] : e, k = Math.max(0, Math.min(n - 1, Math.round((c.clientX - b.left) / b.width * (n - 1))));
    $('#hl').setAttribute('x1', X(k)); $('#hl').setAttribute('x2', X(k)); $('#hl').style.display = '';
    $('#rhov').innerHTML = `<b>${day(S.dates[k])}</b> · <span style="color:${RC[S.regime[k]]}">${RGD.names[S.regime[k]]}</span> · index ${S.index[k].toLocaleString('en-IN')}`;
  };
}

/* ---------- Price Forecast ---------- */
function lc(sr, n, o = {}) {
  const W = 640, Hh = 230, P = 46, all = sr.flatMap(s => s.p.map(p => p[1])).concat(o.band || []), a = Math.min(...all), b = Math.max(...all), pad = (b - a) * .08 || 1, lo = a - pad, hi = b + pad;
  const X = i => P + i / n * (W - P - 10), Y = v => Hh - 24 - (v - lo) / (hi - lo) * (Hh - 36);
  let s = `<svg class="ch" viewBox="0 0 ${W} ${Hh}" role="img" aria-label="${esc(o.al || 'Price chart')}">`;
  for (let t = 0; t < 4; t++) { const v = lo + (hi - lo) * t / 3; s += `<line x1="${P}" x2="${W - 10}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--ln)"/><text x="${P - 6}" y="${Y(v) + 4}" font-size="11" text-anchor="end" fill="var(--mut)">${Math.round(v).toLocaleString('en-IN')}</text>`; }
  if (o.band) s += `<line x1="${X(n)}" x2="${X(n)}" y1="${Y(o.band[0])}" y2="${Y(o.band[1])}" stroke="var(--ac)" stroke-width="8" opacity=".25" stroke-linecap="round"/>`;
  sr.forEach(q => s += `<polyline points="${q.p.map(p => X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join(' ')}" fill="none" stroke="${q.c}" stroke-width="2" ${q.d ? 'stroke-dasharray="5 4"' : ''}/>`);
  (o.lab || []).forEach(l => s += `<text x="${X(l[0])}" y="${Hh - 6}" font-size="11" fill="var(--mut)" text-anchor="${l[2] || 'middle'}">${l[1]}</text>`);
  return s + '</svg>';
}
async function loadForecastList() {
  try {
    const l = await api.forecastList();
    $('#fs').innerHTML = l.symbols.map(s => `<option value="${esc(s.symbol)}">${esc(s.symbol)}${s.trained ? '' : ' — no model'}</option>`).join('');
    loadForecast();
  } catch (e) { fail($('#fc'), e); }
}
async function loadForecast() {
  const el = $('#fc'); el.innerHTML = '<div class="panel mut">Loading…</div>';
  try {
    const f = await api.forecast($('#fs').value), h = f.hist, n = h.length - 1, asof = day(f.asof);
    if (!f.trained) {
      const tr = (h[n] - h[n - 5]) / h[n - 5] / 10, fc = h[n] * (1 + tr), r1 = h[n] / h[n - 1] - 1;
      el.innerHTML = `<div class="g2"><div class="panel"><h2>${esc(f.symbol)} · last 60 days</h2><div class="lg"><span><i style="background:var(--ink)"></i>Actual close</span><span><i style="background:var(--mut)"></i>Placeholder trend, not a model forecast</span></div>${lc([{ c: 'var(--ink)', p: h.map((v, i) => [i, v]) }, { c: 'var(--mut)', d: 1, p: [[n, h[n]], [n + 1, fc]] }], n + 1, { lab: [[0, '60 days ago', 'start'], [n + 1, 'Next day', 'end']], al: f.symbol + ' recent closes' })}
        <div class="note warn"><b>No trained model for ${esc(f.symbol)} yet.</b> Train the shared model once with <code>python -m scripts.train_lstm</code> (needs PyTorch). It then works for every stock automatically. The dashed line is only a trend placeholder.</div></div>
        <aside class="panel"><h2>${esc(f.name)}</h2><div style="font:600 32px Newsreader,serif;margin:10px 0 0">${inr(h[n])} <span class="${cl(r1)}" style="font:500 15px 'Instrument Sans'">${sg(r1)}</span></div><small>Last close, ${asof}</small></aside></div>`; return;
    }
    const m = f.metrics, T = f.test.actual.length, nx = f.next, ls = f.last, ch = nx.close / ls.close - 1, beats = m.mape < m.naive_mape;
    const row = (lbl, k) => { const d = nx[k] / ls[k] - 1, fmt = v => k === 'volume' ? (v / 1e6).toFixed(1) + ' M' : v.toFixed(1); return `<tr><td>${lbl}</td><td>${fmt(ls[k])}</td><td><b>${fmt(nx[k])}</b></td><td class="${cl(d)}">${sg(d)}</td></tr>`; };
    el.innerHTML = `<div class="g2"><div><div class="panel"><h2>Last 40 days and the next trading day</h2><div class="lg"><span><i style="background:var(--ink)"></i>Actual close</span><span><i style="background:var(--ac)"></i>Forecast close with typical error band</span></div>${lc([{ c: 'var(--ink)', p: h.map((v, i) => [i, v]) }, { c: 'var(--ac)', d: 1, p: [[n, h[n]], [n + 1, nx.close]] }], n + 1, { band: [nx.close * (1 - m.mape), nx.close * (1 + m.mape)], lab: [[0, '40 days ago', 'start'], [n + 1, 'Next day', 'end']], al: f.symbol + ' recent closes and next-day forecast' })}</div>
      <div class="panel" style="margin-top:16px"><h2>How the model did on days it never saw</h2><div class="lg"><span><i style="background:var(--ink)"></i>Actual close</span><span><i style="background:var(--am)"></i>Predicted close</span></div>${lc([{ c: 'var(--ink)', p: f.test.actual.map((v, i) => [i, v]) }, { c: 'var(--am)', p: f.test.pred.map((v, i) => [i, v]) }], T - 1, { lab: [[0, day(f.test.dates[0], { day: 'numeric', month: 'short' }), 'start'], [T - 1, day(f.test.dates[T - 1]), 'end']], al: 'Actual versus predicted close on the test set' })}
      <div class="note warn"><b>Read this chart carefully.</b> The prediction line follows yesterday’s price closely, as most next-day models do. A model only adds value if it beats the naive guess “tomorrow equals today”. ${beats ? `Here it does: ${pc(m.mape, 1)} average error against ${pc(m.naive_mape, 1)} for the naive guess.` : `Here it does not: the naive guess is off by ${pc(m.naive_mape, 1)} on average against ${pc(m.mape, 1)} for the LSTM.`}</div></div></div>
      <aside class="panel"><h2>${esc(f.symbol)} next day</h2><small>${esc(f.name)} · after ${asof}</small><div style="font:600 32px Newsreader,serif;margin:10px 0 0">${inr(nx.close)} <span class="${cl(ch)}" style="font:500 15px 'Instrument Sans'">${sg(ch)}</span></div><small>Forecast close, vs last close ${inr(ls.close)}</small>
      <table style="min-width:0;margin-top:12px" class="lf"><thead><tr><th></th><th>Last</th><th>Forecast</th><th>Change</th></tr></thead><tbody>${row('Open', 'open')}${row('High', 'high')}${row('Low', 'low')}${row('Close', 'close')}${row('Volume', 'volume')}</tbody></table>
      <h2 style="margin-top:18px">Accuracy</h2><div class="kp" style="grid-template-columns:1fr 1fr"><div><small>R² on test days</small><b>${m.r2_test.toFixed(2)}</b></div><div><small>R² on training days</small><b>${m.r2_train == null ? '—' : m.r2_train.toFixed(2)}</b></div><div><small>Model close error</small><b>${pc(m.mape, 1)}</b></div><div><small>“Same as today” error</small><b>${pc(m.naive_mape, 1)}</b></div></div>
      <small>Error is the average gap between predicted and actual close on ${m.n_test} test days. ${f.model === 'global' ? 'One model trained on all NIFTY 50 stocks produced this forecast' + (f.model_info && f.model_info.trained_at ? ` (weights from ${esc(f.model_info.trained_at.slice(0, 10))})` : '') + '. Across all stocks on its test days its next-day close error was ' + (f.model_info && f.model_info.test_close_mape != null ? pc(f.model_info.test_close_mape, 2) + ' against ' + pc(f.model_info.test_naive_close_mape, 2) + ' for “same as today”' : 'close to the naive guess') + '.' : 'This stock has its own separately trained model.'}${m.in_sample ? ' This stock is too new to have enough test days, so the latest 60 days are shown (the model may have seen them in training).' : ''} Treat this as a learning demo.</small></aside></div>`;
  } catch (e) { fail(el, e); }
}
$('#fs').onchange = loadForecast;

/* ---------- Daily sync status ---------- */
let wasRunning = false, pollT = null;
async function loadSync() {
  try {
    const s = await api.syncStatus(), ls = s.last_success, run = s.running;
    const state = run ? 'running' : ls ? ls.status : 'idle', label = run ? 'Syncing now…' : ls ? (ls.status === 'ok' ? 'Up to date' : 'Partly synced') : 'Not synced yet';
    ['#nd', '#sdd'].forEach(i => $(i).className = 'sd-dot ' + state);
    $('#sds').textContent = label;
    $('#nsync').textContent = run ? 'Syncing data…' : `Data through ${s.data_through ? day(s.data_through, { day: 'numeric', month: 'short' }) : '—'}${ls ? ' · synced ' + stamp(ls.finished_at) : ''}`;
    $('#sdn').textContent = s.enabled ? (s.next_run ? `Next sync ${stamp(s.next_run)} IST (daily ${s.schedule})` : `Daily at ${s.schedule}`) : 'Daily sync is switched off';
    $('#sdbtn').disabled = run;
    if (wasRunning && !run) { loadRanking(); loadRegime(); loadForecastList(); }
    wasRunning = run; clearTimeout(pollT); pollT = setTimeout(loadSync, run ? 4000 : 60000);
  } catch (e) { $('#nsync').textContent = 'Backend offline'; $('#sds').textContent = 'Backend offline'; pollT = setTimeout(loadSync, 15000); }
}
$('#sdbtn').onclick = async () => {
  try { await api.runSync(localStorage.getItem('nrd_token') || ''); }
  catch (e) { if (e.status === 401) { const t = prompt('Admin token'); if (t) { localStorage.setItem('nrd_token', t); try { await api.runSync(t); } catch (_) { } } } }
  loadSync();
};

/* ---------- Shell ---------- */
const PG = ['ranking', 'regime', 'forecast'];
function route() {
  const h = (location.hash || '#ranking').slice(1), p = PG.includes(h) ? h : 'ranking';
  PG.forEach(i => $('#' + i).classList.toggle('hide', i !== p));
  document.querySelectorAll('.sd a').forEach(a => a.getAttribute('href') === '#' + p ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  $('#sd').classList.remove('open'); $('#mb').setAttribute('aria-expanded', 'false'); window.scrollTo(0, 0);
}
addEventListener('hashchange', route);
$('#mb').onclick = () => { const o = $('#sd').classList.toggle('open'); $('#mb').setAttribute('aria-expanded', o); };
$('#th').onclick = () => { const d = document.documentElement; d.dataset.theme = getComputedStyle(d).colorScheme === 'dark' ? 'light' : 'dark'; };
$('#sdreg').style.cursor = 'pointer'; $('#sdreg').onclick = () => location.hash = '#regime';
route(); loadRanking(); loadRegime(); loadForecastList(); loadSync();
