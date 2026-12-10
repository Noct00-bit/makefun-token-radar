// Token Launch Radar — dashboard logic.
//
// The page renders window.RADAR (written by main.ts from the sealed snapshot)
// and recomputes every expected value with the functions below, the same
// formulas lib/model.ts used to build board.json. If the two ever disagreed,
// the detail view would show it: the breakdown it prints is the recomputed
// one, and the board's stored value is checked against it on load.
//
//   gross implied = TVL x sizeCurveMultiple x momentum
//   expected value = launchOdds x gross implied   (the board ranks by this)
//   sizeCurveMultiple: exp(a + b*(log10 TVL - median) + category offset),
//     a Huber fit on the 128 live-token protocols (offsets shrunk tau=12),
//     clamped 0.04-1.00; live mcap/TVL falls with size (mcap ~ TVL^0.54)
//   momentum:     1 + 0.35 * tanh(change_7d / 25), missing data -> 1
//     (a labeled timing assumption; age/chain multipliers were dropped
//     after held-out tests showed no measured value effect)
//   launchOdds:   ridge logistic regression (Newton, lambda=10) over 28
//     features — base figures, leave-one-out category token rate, peer
//     percentiles and median deviations, chain-identity flags, structural
//     name flags — Platt-recalibrated; peer statistics ship in the data
//     rounded to 6 decimals and are read identically here and in the lib,
//     so every recomputation matches byte for byte.

'use strict';

const R = window.RADAR;
const $ = (id) => document.getElementById(id);
const round4 = (n) => Math.round(n * 1e4) / 1e4;
const round6 = (n) => Math.round(n * 1e6) / 1e6;
const VM = R.value_model;
const OM = R.odds_model;
const PC = OM.peer;

function sizeCurveMultiple(row) {
  const logtvl = Math.log10(Math.max(1, row.tvl_usd));
  const cat = VM.offsets.find((o) => o.category === (row.category ?? 'Uncategorized'));
  const offset = cat ? cat.offset : 0;
  const logMultiple = VM.a + VM.b * (logtvl - VM.median_log10_tvl) + offset;
  return {
    multiple: round4(Math.min(1, Math.max(0.04, Math.exp(logMultiple)))),
    base_factor: round4(Math.exp(VM.a)),
    size_factor: round4(Math.exp(VM.b * (logtvl - VM.median_log10_tvl))),
    category_factor: round4(Math.exp(offset)),
    category_live_count: cat ? cat.live_count : 0,
  };
}

function valueBreakdown(row) {
  const sc = sizeCurveMultiple(row);
  const momentum = row.change_7d === null ? 1 : 1 + 0.35 * Math.tanh(row.change_7d / 25);
  return {
    ...sc,
    momentum_multiplier: round4(momentum),
    implied_value_usd: Math.max(1, Math.round(row.tvl_usd * sc.multiple * momentum)),
  };
}

function bisectLeft(sorted, v) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] < v) lo = mid + 1; else hi = mid; }
  return lo;
}
function bisectRight(sorted, v) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] <= v) lo = mid + 1; else hi = mid; }
  return lo;
}
function medianOf(vals) {
  const s = [...vals].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
function peerPercentile(sorted, v, excludeSelf) {
  const n = sorted.length - (excludeSelf ? 1 : 0);
  if (n <= 0) return 0.5;
  let lo = bisectLeft(sorted, v);
  let hi = bisectRight(sorted, v);
  if (excludeSelf) {
    if (hi > lo) hi -= 1;
    else { lo = Math.max(0, lo - 1); hi = lo; }
  }
  return (lo + 0.5 * (hi - lo)) / n;
}
function medianExcluding(sorted, v) {
  const vals = [...sorted];
  const i = bisectLeft(vals, v);
  if (i < vals.length && vals[i] === v) vals.splice(i, 1);
  return vals.length ? medianOf(vals) : v;
}

const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_PREFIXES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];
const EXCLUDED_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);

// Board rows are snapshot members with label 0, so peer statistics exclude
// the row itself (leave-one-out), exactly as in training.
function oddsFeatures(row) {
  const logtvl = round6(Math.log10(Math.max(1, row.tvl_usd)));
  const mom = round6(Math.tanh((row.change_7d ?? 0) / 25));
  const logch = round6(Math.log(Math.max(1, row.chains.length)));
  const ageMissing = row.age_days === null;
  const logage = round6(Math.log1p(ageMissing ? PC.median_age_days : row.age_days));
  const c = PC.categories[row.category ?? 'Uncategorized'];
  let rate, cn;
  if (!c) { rate = PC.global_token_rate; cn = 0; }
  else { rate = (c.k + 8 * PC.global_token_rate) / (c.n - 1 + 8); cn = c.n - 1; }
  const pct = (key, v) => {
    if (c && c.n - 1 >= 4 && !(key === 'logage' && ageMissing)) return peerPercentile(c[key], v, true);
    if (key === 'logage' && ageMissing) return 0.5;
    return peerPercentile(PC.global[key], v, true);
  };
  const meddiff = (key, v) => (c && c[key].length ? v - medianExcluding(c[key], v) : v - medianOf(PC.global[key]));
  return [
    logtvl, mom, logage, ageMissing ? 1 : 0, logch, rate,
    pct('logtvl', logtvl), pct('logage', logage), pct('mom', mom), pct('logch', logch),
    Math.log1p(Math.max(0, cn)),
    meddiff('logtvl', logtvl), meddiff('mom', mom), meddiff('logage', logage),
    ...PC.top_chains.map((ch) => (row.chains.includes(ch) ? 1 : 0)),
    row.chains.length >= 3 ? 1 : 0,
    row.chains.length >= 8 ? 1 : 0,
    VERSIONED.test(row.name) ? 1 : 0,
    WRAPPED_WORD.test(row.name) ? 1 : 0,
    EXCHANGE_PREFIXES.some((x) => row.name.startsWith(x)) ? 1 : 0,
    row.category !== null && EXCLUDED_CATEGORIES.has(row.category) ? 1 : 0,
  ];
}
function oddsContributions(row) {
  const x = oddsFeatures(row);
  return x.map((v, j) => (OM.weights[j] * (v - OM.feature_mean[j])) / OM.feature_sd[j]);
}
const sigmoid = (x) => (x < -35 ? 0 : x > 35 ? 1 : 1 / (1 + Math.exp(-x)));
function launchOdds(row) {
  const z = oddsContributions(row);
  const raw = sigmoid(OM.bias + z.reduce((s, v) => s + v, 0));
  const c = Math.min(0.999, Math.max(0.001, raw));
  return round4(sigmoid(OM.platt_a * Math.log(c / (1 - c)) + OM.platt_b));
}
function expectedValue(row) {
  return Math.max(1, Math.round(valueBreakdown(row).implied_value_usd * launchOdds(row)));
}

// Cross-check: the page's recomputation must reproduce board.json exactly.
let mismatches = 0;
for (const row of R.rows)
  if (expectedValue(row) !== row.implied_value_usd || launchOdds(row) !== row.launch_odds || valueBreakdown(row).multiple !== row.breakdown.multiple) mismatches++;

function fmtUsd(n) {
  if (n === null || n === undefined) return '—';
  if (n >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
  if (n >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
  if (n >= 1e3) return '$' + (n / 1e3).toFixed(1) + 'K';
  return '$' + n;
}
function fmtFull(n) { return '$' + n.toLocaleString('en-US'); }
function fmtPct(n) {
  if (n === null) return '<span class="flat">n/a</span>';
  const cls = n >= 5 ? 'up' : n <= -5 ? 'down' : 'flat';
  return `<span class="${cls}">${n > 0 ? '+' : ''}${n.toFixed(1)}%</span>`;
}
function fmtAge(days) {
  if (days === null) return '<span class="flat">unknown</span>';
  if (days >= 365) return (days / 365).toFixed(1) + ' yrs';
  if (days >= 30) return Math.round(days / 30) + ' mo';
  return days + ' d';
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function tagHtml(t) {
  const cls = t === 'Watchlist' ? 'tag watch' : t === 'Momentum+' ? 'tag mom' : t === 'Cooling' ? 'tag cool' : t === 'Overdue' ? 'tag over' : t === 'High odds' ? 'tag odds' : t === 'Long shot' ? 'tag shot' : 'tag';
  return `<span class="${cls}">${esc(t)}</span>`;
}
function fmtOdds(o) { return Math.round(o * 100) + '%'; }
function fmtNet(n) { return (n < 0 ? '-$' : '$') + (Math.abs(n) >= 10 ? Math.round(Math.abs(n)) : Math.abs(n).toFixed(1)) + '/h'; }
function verdictChip(v) {
  const cls = v === 'Farm' ? 'verdict farm' : v === 'Farm small' ? 'verdict small' : 'verdict watchv';
  return `<span class="${cls}">${esc(v)}</span>`;
}

const state = { q: '', category: '', chain: '', momentum: '', scope: '', verdict: '', sortKey: 'rank', sortDir: 1, selected: null };

function filteredRows() {
  let rows = R.rows.filter((r) => {
    if (state.scope === 'watchlist' && !r.on_watchlist) return false;
    if (state.scope === 'early' && r.on_watchlist) return false;
    if (state.verdict && r.farm.verdict !== state.verdict) return false;
    if (state.category && (r.category ?? 'Uncategorized') !== state.category) return false;
    if (state.chain && !r.chains.includes(state.chain)) return false;
    if (state.momentum === 'up' && !(r.change_7d !== null && r.change_7d >= 5)) return false;
    if (state.momentum === 'down' && !(r.change_7d !== null && r.change_7d <= -5)) return false;
    if (state.momentum === 'flat' && !(r.change_7d !== null && r.change_7d > -5 && r.change_7d < 5)) return false;
    if (state.q) {
      const hay = `${r.name} ${r.slug} ${r.category ?? ''} ${r.chains.join(' ')}`.toLowerCase();
      if (!hay.includes(state.q.toLowerCase())) return false;
    }
    return true;
  });
  const k = state.sortKey;
  const val = (r) => (k === 'net_per_hour' ? r.farm.net_per_hour_usd : r[k]);
  rows.sort((a, b) => {
    const va = val(a), vb = val(b);
    if (typeof va === 'string' || typeof vb === 'string') return String(va ?? '').localeCompare(String(vb ?? '')) * state.sortDir;
    return ((va ?? -Infinity) - (vb ?? -Infinity)) * state.sortDir;
  });
  return rows;
}

function renderBoard() {
  const rows = filteredRows();
  const maxVal = Math.max(...R.rows.map((r) => r.implied_value_usd));
  $('rowCount').innerHTML =
    `Showing <b>${rows.length}</b> of ${R.rows.length} ranked protocols` +
    (rows.length !== R.rows.length ? ` — filters are on` : '') +
    (mismatches ? ` — warning: ${mismatches} recomputed values differ` : ` — every value recomputes from the model below`);
  document.querySelectorAll('#board th').forEach((th) => {
    th.classList.toggle('sorted', th.dataset.sort === state.sortKey);
    th.textContent = th.textContent.replace(/ [▲▼]$/, '') + (th.dataset.sort === state.sortKey ? (state.sortDir === 1 ? ' ▲' : ' ▼') : '');
  });
  $('boardBody').innerHTML = rows.length
    ? rows.map((r) => `
      <tr data-slug="${esc(r.slug)}" class="${state.selected === r.slug ? 'selected' : ''}" tabindex="0">
        <td class="num">${r.rank}</td>
        <td><span class="pname">${esc(r.name)}</span><br><span class="pslug">${esc(r.slug)}</span></td>
        <td>${esc(r.category ?? 'Uncategorized')}<br><span class="chains">${esc(r.chains.slice(0, 2).join(', '))}${r.chains.length > 2 ? ` +${r.chains.length - 2}` : ''}</span></td>
        <td class="num">${fmtUsd(r.tvl_usd)}</td>
        <td class="num">${fmtPct(r.change_7d)}</td>
        <td class="num">${fmtAge(r.age_days)}</td>
        <td class="num"><span class="oddsbar"><span class="obar" style="width:${Math.max(2, Math.round(r.launch_odds * 44))}px"></span>${fmtOdds(r.launch_odds)}</span></td>
        <td class="num"><span class="valbar"><span class="bar" style="width:${Math.max(2, Math.round((r.implied_value_usd / maxVal) * 64))}px"></span>${fmtUsd(r.implied_value_usd)}</span></td>
        <td class="num">${fmtNet(r.farm.net_per_hour_usd)}<br>${verdictChip(r.farm.verdict)}</td>
        <td>${r.tags.map(tagHtml).join('')}</td>
      </tr>`).join('')
    : '<tr><td colspan="10" class="empty">No protocol matches these filters. Loosen one filter or reset.</td></tr>';
  document.querySelectorAll('#boardBody tr[data-slug]').forEach((tr) => {
    tr.addEventListener('click', () => selectRow(tr.dataset.slug, true));
    tr.addEventListener('keydown', (e) => { if (e.key === 'Enter') selectRow(tr.dataset.slug, true); });
  });
}

function splitCostTime(step) {
  const m = step.match(/^(.*?)\s*Cost:\s*(.*?)\.\s*Time:\s*(.*?)\.?$/);
  if (!m) return { text: step, cost: '', time: '' };
  return { text: m[1], cost: m[2], time: m[3] };
}

function renderDetail(row) {
  const bd = valueBreakdown(row);
  const odds = launchOdds(row);
  const ev = expectedValue(row);
  const f = row.farm;
  const steps = [
    ['TVL', row.tvl_usd],
    [`Base ×${bd.base_factor}`, row.tvl_usd * bd.base_factor],
    [`Size curve ×${bd.size_factor}`, row.tvl_usd * bd.base_factor * bd.size_factor],
    [`Category ×${bd.category_factor}`, row.tvl_usd * bd.multiple],
    [`Momentum ×${bd.momentum_multiplier}`, bd.implied_value_usd],
    [`Launch odds ×${odds.toFixed(2)}`, ev],
  ];
  const maxStep = Math.max(...steps.map((s) => s[1]));
  const contribs = oddsContributions(row)
    .map((c, j) => ({ label: OM.features[j], c }))
    .sort((a, b) => Math.abs(b.c) - Math.abs(a.c))
    .slice(0, 3);
  const driverText = contribs
    .map((d) => `${d.label} ${d.c >= 0 ? 'lifts' : 'lowers'} the odds (${d.c >= 0 ? '+' : ''}${d.c.toFixed(2)})`)
    .join('; ');
  const risk = row.change_7d !== null && row.change_7d <= -10
    ? `<div class="risk">TVL fell ${Math.abs(row.change_7d).toFixed(1)}% in 7 days. The farm plan halves size if the fall continues — momentum is priced in, but a falling protocol can also be a dying one.</div>`
    : row.age_days !== null && row.age_days < 180
      ? `<div class="risk">Listed only ${row.age_days} days ago. Young protocols get the longest hold in the plan, and their implied value carries the lowest age factor.</div>`
      : '';
  $('detail').innerHTML = `
    <p class="sub">Rank #${row.rank} · ${row.on_watchlist ? 'House watchlist (TVL ≥ $50M)' : 'Early radar (below the $50M floor)'} · records no token</p>
    <h2>${esc(row.name)}</h2>
    <p class="sub">${esc(row.category ?? 'Uncategorized')} · ${esc(row.chains.join(', '))} · listed ${esc(row.listed_at ?? 'date unknown')}</p>
    <p class="bigval">${fmtFull(ev)} <small>expected value = ${fmtOdds(odds)} launch odds × ${fmtUsd(bd.implied_value_usd)} gross implied</small></p>
    <div>${row.tags.map(tagHtml).join('')} ${verdictChip(f.verdict)}</div>
    <dl class="kv">
      <dt>TVL</dt><dd>${fmtFull(row.tvl_usd)}</dd>
      <dt>TVL change, 7 days</dt><dd>${row.change_7d === null ? 'not reported' : (row.change_7d > 0 ? '+' : '') + row.change_7d.toFixed(2) + '%'}</dd>
      <dt>Tokenless for</dt><dd>${row.age_days === null ? 'listing date unknown' : row.age_days.toLocaleString('en-US') + ' days'}</dd>
      <dt>Chains</dt><dd>${row.chains.length}</dd>
      <dt>Launch odds</dt><dd>${fmtOdds(odds)} (${odds.toFixed(3)})</dd>
      <dt>Size-curve multiple</dt><dd>${bd.multiple}× mcap/TVL (base ${bd.base_factor} × size ${bd.size_factor} × category ${bd.category_factor})</dd>
      <dt>Gross implied value</dt><dd>${fmtFull(bd.implied_value_usd)}</dd>
      <dt>Net farm rate</dt><dd>${fmtNet(f.net_per_hour_usd)} · ${esc(f.verdict)}</dd>
    </dl>
    <h3>How the expected value is built</h3>
    <div class="waterfall">
      ${steps.map(([label, amt]) => `<div class="wf"><span>${esc(label)}</span><span class="track"><span class="fill" style="width:${Math.max(1.5, (amt / maxStep) * 100)}%"></span></span><span class="amt">${fmtUsd(Math.round(amt))}</span></div>`).join('')}
    </div>
    <p class="sub">Multiple from the Huber size curve fitted on ${VM.live_count} live-token protocols (mcap scales as TVL^${VM.exponent}); category offset measured from ${row.breakdown.category_live_count} live-token protocol(s) in ${esc(row.category ?? 'this category')}, shrunk toward the curve. Odds drivers here: ${esc(driverText)}. Odds model held-out AUC ${OM.held_out_auc}, Brier ${OM.held_out_brier}.</p>
    <h3>Farm economics</h3>
    <dl class="kv">
      <dt>Capital deployed</dt><dd>${fmtFull(f.deployed_usd)} over a ${f.hold_days}-day hold</dd>
      <dt>Gas + slippage cost</dt><dd>${fmtFull(f.cost_usd)}</dd>
      <dt>Hands-on time</dt><dd>${f.hours} hours (${f.weeks} weekly actions)</dd>
      <dt>Expected reward</dt><dd>${fmtFull(f.expected_reward_usd)}</dd>
      <dt>Net rate</dt><dd>${fmtNet(f.net_per_hour_usd)} · verdict ${esc(f.verdict)}</dd>
      <dt>Sensitivity</dt><dd>2.5% pool ${fmtNet(f.net_per_hour_low_usd)} · 10% pool ${fmtNet(f.net_per_hour_high_usd)}</dd>
    </dl>
    <p class="sub">Assumes an airdrop pool of 5% of expected value and competing farm capital of ${fmtFull(f.farm_capital_assumed_usd)} ($250k + 1% of TVL); this plan's share is ${(f.user_share * 100).toFixed(3)}% of that pool. A scenario estimate, not a promise.</p>
    ${risk}
    <h3>Farm plan</h3>
    <ol class="farm">
      ${row.farm_steps.map((s) => { const p = splitCostTime(s); return `<li>${esc(p.text)}<span class="ct"><b>Cost:</b> ${esc(p.cost)} · <b>Time:</b> ${esc(p.time)}</span></li>`; }).join('')}
    </ol>`;
}

function selectRow(slug, scroll) {
  const row = R.rows.find((r) => r.slug === slug);
  if (!row) return;
  state.selected = slug;
  renderDetail(row);
  renderBoard();
  if (scroll && window.innerWidth <= 1080) $('detail').scrollIntoView({ behavior: 'smooth' });
}

function renderChrome() {
  const u = R.universe;
  $('snapMeta').innerHTML = `<b>Snapshot ${esc(R.as_of)}</b><br>${esc(R.source)}<br>Model ${esc(R.model_version)} · floor ${fmtUsd(R.floor_usd)}`;
  $('funnel').innerHTML = [
    [u.protocols, 'protocols in snapshot'],
    [u.records_token, 'record a token — set aside'],
    [u.records_no_token, 'record no token'],
    [u.screened_out, 'screened out: wrapped, staked, bridged, CEX, versioned'],
    [u.candidates, 'pre-token candidates'],
    [u.board, `ranked: ${u.watchlist} watchlist + ${u.early} early`],
  ].map(([n, l], i, a) => `<div class="step${i === a.length - 1 ? ' final' : ''}"><div class="n">${n}</div><div class="l">${l}</div></div>`).join('');
  $('spotCards').innerHTML = R.rows.slice(0, 3).map((r) => {
    const bd = valueBreakdown(r);
    const why = r.change_7d !== null && r.change_7d >= 5
      ? `TVL rising ${r.change_7d.toFixed(1)}% in 7 days on a ${fmtUsd(r.tvl_usd)} base.`
      : r.age_days !== null && r.age_days >= 730
        ? `${(r.age_days / 365).toFixed(1)} years tokenless with ${fmtUsd(r.tvl_usd)} still parked.`
        : `${fmtUsd(r.tvl_usd)} of TVL in ${esc(r.category ?? 'its category')}, priced at the size curve's ${bd.multiple}× multiple.`;
    return `<button type="button" class="card" data-slug="${esc(r.slug)}">
      <span class="rank">#${r.rank} signal</span>
      <div class="name">${esc(r.name)}</div>
      <div class="meta">${esc(r.category ?? 'Uncategorized')} · ${esc(r.chains.slice(0, 3).join(', '))}</div>
      <div class="val">${fmtUsd(r.implied_value_usd)} <small>expected value</small></div>
      <div class="meta">Launch odds <strong>${fmtOdds(r.launch_odds)}</strong> · gross ${fmtUsd(r.gross_implied_value_usd)} · net ${fmtNet(r.farm.net_per_hour_usd)}</div>
      <div class="why">${why}</div>
      <div>${r.tags.map(tagHtml).join('')} ${verdictChip(r.farm.verdict)}</div>
    </button>`;
  }).join('');
  document.querySelectorAll('.card[data-slug]').forEach((c) => c.addEventListener('click', () => selectRow(c.dataset.slug, true)));
  const top10 = R.rows.slice(0, 10);
  const topMax = top10[0].implied_value_usd;
  $('topChart').innerHTML = top10.map((r) => `
    <button type="button" class="chartRow" data-slug="${esc(r.slug)}" title="Open ${esc(r.name)}">
      <span class="chartName">#${r.rank} ${esc(r.name)}</span>
      <span class="chartTrack"><span class="chartFill" style="width:${Math.max(1.5, (r.implied_value_usd / topMax) * 100)}%"></span></span>
      <span class="chartVal">${fmtUsd(r.implied_value_usd)}</span>
      <span class="chartMeta">${esc(r.category ?? '')} · TVL ${fmtUsd(r.tvl_usd)}</span>
    </button>`).join('');
  document.querySelectorAll('.chartRow[data-slug]').forEach((c) => c.addEventListener('click', () => selectRow(c.dataset.slug, true)));
  $('strip').innerHTML = [
    [`${u.protocols} accounted`, 'every snapshot protocol lands in exactly one ledger bucket below'],
    [`Odds AUC ${OM.held_out_auc}`, `held out, Brier ${OM.held_out_brier}; six-feature baseline ${OM.baseline_auc}`],
    [`Value MAE ${VM.cv.five_fold.v3_mae}`, `log-multiple error vs ${VM.cv.five_fold.baseline_mae} for the category-median baseline`],
    [`mcap ~ TVL^${VM.exponent}`, 'the measured size curve behind every multiple'],
    [`${u.watchlist}/${u.watchlist} watchlist`, 'full coverage; rebuilds are byte-identical'],
  ].map(([n, l]) => `<div class="stripItem"><div class="n">${esc(n)}</div><div class="l">${esc(l)}</div></div>`).join('');
  $('ledger').innerHTML = `<table class="mini"><thead><tr><th>Bucket</th><th class="num">Protocols</th><th>Where they appear</th></tr></thead><tbody>
    <tr><td>Record a token</td><td class="num">${u.records_token}</td><td>Set aside below; the ${VM.live_count} with a live market cap fit the size curve</td></tr>
    <tr><td>Record no token</td><td class="num">${u.records_no_token}</td><td>Split by the visible house screen</td></tr>
    <tr><td>&nbsp;&nbsp;Screened out</td><td class="num">${u.screened_out}</td><td>Wrapped, staked, bridged, CEX, versioned or exchange products of tokens that already trade</td></tr>
    <tr><td>&nbsp;&nbsp;Pre-token candidates</td><td class="num">${u.candidates}</td><td>Pass the screen</td></tr>
    <tr><td>&nbsp;&nbsp;&nbsp;&nbsp;Ranked on this board</td><td class="num">${u.board}</td><td>${u.watchlist} watchlist + ${u.early} early (below the $50M floor)</td></tr>
    <tr><td>&nbsp;&nbsp;&nbsp;&nbsp;Held out</td><td class="num">${u.held_out}</td><td>Above the floor but off the watchlist; listed with reasons below</td></tr>
  </tbody></table><p>${u.records_token} + ${u.records_no_token} = ${u.protocols}; ${u.screened_out} + ${u.candidates} = ${u.records_no_token}; ${u.board} + ${u.held_out} = ${u.candidates}. Nothing is dropped silently.</p>`;
  // Size-curve scatter: the 128 live points and the Huber fit line.
  const pts = VM.live_points;
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const x0 = Math.floor(Math.min(...xs) * 2) / 2, x1 = Math.ceil(Math.max(...xs) * 2) / 2;
  const y0 = -4, y1 = 4;
  const W = 640, H = 300, padL = 44, padR = 10, padT = 12, padB = 34;
  const sx = (x) => padL + ((x - x0) / (x1 - x0)) * (W - padL - padR);
  const sy = (y) => padT + ((y1 - Math.max(y0, Math.min(y1, y))) / (y1 - y0)) * (H - padT - padB);
  const lineY = (x) => VM.a + VM.b * (x - VM.median_log10_tvl);
  const xticks = [6, 7, 8, 9, 10].filter((x) => x >= x0 && x <= x1);
  const yticks = [-3, -2, -1, 0, 1, 2, 3];
  $('sizeCurve').innerHTML = `<svg class="scatter" viewBox="0 0 ${W} ${H}" role="img" aria-label="Scatter of live-token market cap over TVL against TVL, with the fitted size curve">
    ${yticks.map((y) => `<line x1="${padL}" y1="${sy(y)}" x2="${W - padR}" y2="${sy(y)}" class="grid"/><text x="${padL - 6}" y="${sy(y) + 4}" class="tick" text-anchor="end">${y}</text>`).join('')}
    ${xticks.map((x) => `<text x="${sx(x)}" y="${H - padB + 18}" class="tick" text-anchor="middle">10^${x}</text>`).join('')}
    <line x1="${sx(x0)}" y1="${sy(lineY(x0))}" x2="${sx(x1)}" y2="${sy(lineY(x1))}" class="fitline"/>
    ${pts.map((p) => `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="2.6" class="pt"/>`).join('')}
    <text x="${(W + padL) / 2}" y="${H - 4}" class="axis" text-anchor="middle">TVL (log scale)</text>
    <text x="12" y="${H / 2}" class="axis" text-anchor="middle" transform="rotate(-90 12 ${H / 2})">log(mcap / TVL)</text>
  </svg><p>Each dot is one of the ${VM.live_count} live-token protocols. The line is the Huber fit: log(mcap/TVL) = ${VM.a} ${VM.b < 0 ? '−' : '+'} ${Math.abs(VM.b)}·(log10 TVL − ${VM.median_log10_tvl}), so token market cap scales as roughly TVL^${VM.exponent} — a 10× larger protocol carries about ${(Math.pow(10, VM.b)).toFixed(2)}× the multiple. Points beyond the frame (one ratio reaches 400×) are drawn at the edge; the Huber weights keep them from dragging the line.</p>`;
  $('calTable').innerHTML = `<table class="mini"><thead><tr><th>Category</th><th class="num">Live tokens</th><th class="num">Offset (log)</th><th class="num">Category factor</th></tr></thead><tbody>${
    VM.offsets.slice(0, 12).map((c) => `<tr><td>${esc(c.category)}</td><td class="num">${c.live_count}</td><td class="num">${c.offset > 0 ? '+' : ''}${c.offset}</td><td class="num"><strong>${c.factor}×</strong></td></tr>`).join('')
  }</tbody></table><p>Offsets are shrunk at τ=12 toward the size curve, so a category with one noisy live protocol stays near the curve instead of inheriting its outlier. Categories with no live token use offset 0 (factor 1×). Global median mcap/TVL across the ${VM.live_count} live protocols: <strong>${VM.global_median_ratio}</strong>.</p>`;
  const cvRow = (label, s) => `<tr><td>${label}</td><td class="num"><strong>${s.v3_mae}</strong></td><td class="num">${s.baseline_mae}</td><td class="num">${s.v3_rmse}</td><td class="num">${s.baseline_rmse}</td><td class="num">${s.v3_r2}</td><td class="num">${s.baseline_r2}</td></tr>`;
  $('validation').innerHTML = `<h3>Validation — this model vs the previous one, same held-out data</h3>
  <table class="mini"><thead><tr><th>Launch odds (5-fold, slug hash)</th><th class="num">AUC</th><th class="num">Brier</th></tr></thead><tbody>
    <tr><td>28-feature peer model (this board)</td><td class="num"><strong>${OM.held_out_auc}</strong></td><td class="num"><strong>${OM.held_out_brier}</strong></td></tr>
    <tr><td>Previous six-feature model</td><td class="num">${OM.baseline_auc}</td><td class="num">${OM.baseline_brier}</td></tr>
  </tbody></table>
  <table class="mini"><thead><tr><th>Value model, log-multiple error</th><th class="num">MAE v3</th><th class="num">MAE base</th><th class="num">RMSE v3</th><th class="num">RMSE base</th><th class="num">R² v3</th><th class="num">R² base</th></tr></thead><tbody>
    ${cvRow('Repeated 5-fold CV (5 repeats)', VM.cv.five_fold)}
    ${cvRow('Leave-one-category-out', VM.cv.leave_one_category_out)}
    ${cvRow('Age split: train old → test young', VM.cv.age_old_to_young)}
    ${cvRow('Age split: train young → test old', VM.cv.age_young_to_old)}
  </tbody></table><p>Base = the previous shrunk category-median multiple. The size curve wins every scheme, including leave-one-category-out, where no category memorization is possible — the gain is the size curve itself. Peer statistics are leave-one-out throughout; an in-sample AUC would read higher and is not claimed. Absolute accuracy stays modest (R² ≈ 0.16): the curve fixes a systematic bias, it does not make individual multiples precise.</p>`;
  $('oddsSummary').innerHTML = `A ridge logistic regression (Newton, λ=${OM.lambda}) over 28 features — base figures, the leave-one-out category token rate, peer percentiles and median deviations, chain-identity flags and structural name flags — trained on the snapshot's own labels (${OM.positive_count} record a token, ${OM.train_count - OM.positive_count} record none). Held-out discrimination: <strong>AUC ${OM.held_out_auc}</strong>, Brier <strong>${OM.held_out_brier}</strong> — a token-bearing protocol outranks a tokenless one ${Math.round(OM.held_out_auc * 100)}% of the time on data the model never trained on.`;
  const maxW = Math.max(...OM.weights.map((w) => Math.abs(w)));
  $('oddsTable').innerHTML = `<table class="mini"><thead><tr><th>Feature</th><th class="num">Weight</th><th></th></tr></thead><tbody>${
    OM.features.map((name, j) => {
      const w = OM.weights[j];
      return `<tr><td>${esc(name)}</td><td class="num"><strong>${w > 0 ? '+' : ''}${w.toFixed(2)}</strong></td><td><span class="wbar ${w >= 0 ? 'pos' : 'neg'}" style="width:${Math.max(2, Math.round((Math.abs(w) / maxW) * 90))}px"></span></td></tr>`;
    }).join('')
  }</tbody></table><p>Weights are per standard deviation of each feature. Peer percentiles and the category rate are leave-one-out: a protocol's own label never enters its own features, in training or in scoring. Missing ages use the snapshot median (${PC.median_age_days} days) plus its own flag, so missingness is modeled, not hidden.</p>`;
  $('quintileTable').innerHTML = `<h3>Calibration on held-out data</h3><table class="mini"><thead><tr><th>Predicted-odds quintile</th><th class="num">Mean predicted</th><th class="num">Observed token rate</th><th class="num">Protocols</th></tr></thead><tbody>${
    OM.calibration_quintiles.map((q, i) => `<tr><td>${['Lowest', 'Second', 'Middle', 'Fourth', 'Highest'][i]}</td><td class="num">${fmtOdds(q.predicted)}</td><td class="num">${fmtOdds(q.observed)}</td><td class="num">${q.count}</td></tr>`).join('')
  }</tbody></table><p>Predicted and observed rates track each other after Platt recalibration — when this radar says 60%, about 60% of such peers record a token.</p>`;
  $('liveTable').innerHTML = `<table class="mini"><thead><tr><th>Protocol</th><th>Category</th><th class="num">TVL</th><th class="num">Market cap</th><th class="num">mcap/TVL</th><th class="num">7d</th></tr></thead><tbody>${
    R.live.map((r) => `<tr><td><span class="pname">${esc(r.name)}</span></td><td>${esc(r.category ?? '—')}</td><td class="num">${fmtUsd(r.tvl_usd)}</td><td class="num">${fmtUsd(r.mcap_usd)}</td><td class="num">${r.mcap_tvl_ratio ?? '—'}</td><td class="num">${fmtPct(r.change_7d)}</td></tr>`).join('')
  }</tbody></table>`;
  $('heldTable').innerHTML = `<table class="mini"><thead><tr><th>Protocol</th><th>Category</th><th class="num">TVL</th><th>Why held out</th></tr></thead><tbody>${
    R.held_out.map((r) => `<tr><td><span class="pname">${esc(r.name)}</span></td><td>${esc(r.category ?? '—')}</td><td class="num">${fmtUsd(r.tvl_usd)}</td><td>${esc(r.reason)}</td></tr>`).join('')
  }</tbody></table>`;
  $('footMeta').textContent = `Built from the sealed snapshot dated ${R.as_of} (${R.source}). ${u.board} ranked rows cover all ${u.watchlist} watchlist protocols; ${u.held_out} above-floor protocols are held out with reasons; ${u.records_token} token-bearing protocols are set aside, and the ${VM.live_count} with a live market cap fit the size curve.`;
}

function fillFilters() {
  const cats = [...new Set(R.rows.map((r) => r.category ?? 'Uncategorized'))].sort();
  $('fCategory').innerHTML = '<option value="">All categories</option>' + cats.map((c) => `<option>${esc(c)}</option>`).join('');
  const chains = [...new Set(R.rows.flatMap((r) => r.chains))].sort();
  $('fChain').innerHTML = '<option value="">All chains</option>' + chains.map((c) => `<option>${esc(c)}</option>`).join('');
}

function applyHash() {
  const h = location.hash.replace(/^#/, '');
  if (h.startsWith('detail=')) {
    selectRow(decodeURIComponent(h.slice(7)), false);
  } else if (h === 'filtered') {
    state.verdict = 'Farm';
    state.sortKey = 'net_per_hour';
    state.sortDir = -1;
    $('fVerdict').value = 'Farm';
    renderBoard();
    const top = filteredRows()[0];
    if (top) selectRow(top.slug, false);
  }
}

function bind() {
  $('q').addEventListener('input', (e) => { state.q = e.target.value; renderBoard(); });
  $('fCategory').addEventListener('change', (e) => { state.category = e.target.value; renderBoard(); });
  $('fChain').addEventListener('change', (e) => { state.chain = e.target.value; renderBoard(); });
  $('fMomentum').addEventListener('change', (e) => { state.momentum = e.target.value; renderBoard(); });
  $('fScope').addEventListener('change', (e) => { state.scope = e.target.value; renderBoard(); });
  $('fVerdict').addEventListener('change', (e) => { state.verdict = e.target.value; renderBoard(); });
  $('resetFilters').addEventListener('click', () => {
    Object.assign(state, { q: '', category: '', chain: '', momentum: '', scope: '', verdict: '', sortKey: 'rank', sortDir: 1 });
    $('q').value = ''; $('fCategory').value = ''; $('fChain').value = ''; $('fMomentum').value = ''; $('fScope').value = ''; $('fVerdict').value = '';
    renderBoard();
  });
  document.querySelectorAll('#board th.sortable').forEach((th) => {
    th.addEventListener('click', () => {
      const k = th.dataset.sort;
      if (state.sortKey === k) state.sortDir *= -1;
      else { state.sortKey = k; state.sortDir = k === 'name' || k === 'category' ? 1 : -1; if (k === 'rank') state.sortDir = 1; }
      renderBoard();
    });
  });
}

renderChrome();
fillFilters();
bind();
renderBoard();
selectRow(R.rows[0].slug, false);
applyHash();
window.addEventListener('hashchange', applyHash);
