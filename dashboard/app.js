// Token Launch Radar — dashboard logic.
//
// The page renders window.RADAR (written by main.ts from the sealed snapshot)
// and recomputes every expected value with the functions below, the same
// formulas lib/model.ts used to build board.json. If the two ever disagreed,
// the detail view would show it: the breakdown it prints is the recomputed
// one, and the board's stored value is checked against it on load.
//
//   gross implied = TVL x categoryMultiple x momentum x tokenlessAge x chainBreadth
//   expected value = launchOdds x gross implied   (the board ranks by this)
//   categoryMultiple: median mcap/TVL of live-token protocols in the category,
//     log-shrunk toward the global median (pseudo-count 6), clamped 0.04-1.00
//   momentum:     1 + 0.35 * tanh(change_7d / 25), missing data -> 1
//   tokenlessAge: 0.75 + 0.45 * (1 - exp(-ageDays / 540)), unknown age -> 365d
//   chainBreadth: min(1.12, 1 + 0.04 * ln(chainCount))
//   launchOdds:   Platt-recalibrated logistic regression over log10 TVL,
//     tanh(7d/25), log1p(age) with median imputation + missing flag,
//     log(chain count) and the shrunk category token rate; coefficients,
//     held-out AUC and calibration quintiles ship in the data.

'use strict';

const R = window.RADAR;
const $ = (id) => document.getElementById(id);
const round4 = (n) => Math.round(n * 1e4) / 1e4;

function categoryMultiple(category) {
  const hit = R.calibration.categories.find((c) => c.category === (category ?? 'Uncategorized'));
  return hit ? hit.multiple : Math.min(1, Math.max(0.04, R.calibration.global_median));
}

function valueBreakdown(row) {
  const multiple = categoryMultiple(row.category);
  const momentum = row.change_7d === null ? 1 : 1 + 0.35 * Math.tanh(row.change_7d / 25);
  const ageForModel = row.age_days === null ? 365 : row.age_days;
  const age = 0.75 + 0.45 * (1 - Math.exp(-ageForModel / 540));
  const chains = Math.min(1.12, 1 + 0.04 * Math.log(Math.max(1, row.chains.length)));
  return {
    category_multiple: multiple,
    momentum_multiplier: round4(momentum),
    age_multiplier: round4(age),
    chain_multiplier: round4(chains),
    implied_value_usd: Math.max(1, Math.round(row.tvl_usd * multiple * momentum * age * chains)),
  };
}

const OM = R.odds_model;
function oddsFeatures(row) {
  return [
    Math.log10(Math.max(1, row.tvl_usd)),
    Math.tanh((row.change_7d ?? 0) / 25),
    Math.log1p(row.age_days === null ? OM.median_age_days : row.age_days),
    row.age_days === null ? 1 : 0,
    Math.log(Math.max(1, row.chains.length)),
    OM.category_rates[row.category ?? 'Uncategorized'] ?? OM.global_token_rate,
  ];
}
function oddsContributions(row) {
  const x = oddsFeatures(row);
  return x.map((v, j) => (OM.weights[j] * (v - OM.feature_mean[j])) / OM.feature_sd[j]);
}
function launchOdds(row) {
  const z = oddsContributions(row);
  const raw = 1 / (1 + Math.exp(-(OM.bias + z.reduce((s, v) => s + v, 0))));
  const c = Math.min(0.999, Math.max(0.001, raw));
  return round4(1 / (1 + Math.exp(-(OM.platt_a * Math.log(c / (1 - c)) + OM.platt_b))));
}
function expectedValue(row) {
  return Math.max(1, Math.round(valueBreakdown(row).implied_value_usd * launchOdds(row)));
}

// Cross-check: the page's recomputation must reproduce board.json exactly.
let mismatches = 0;
for (const row of R.rows) if (expectedValue(row) !== row.implied_value_usd || launchOdds(row) !== row.launch_odds) mismatches++;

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
    [`Category ×${bd.category_multiple}`, row.tvl_usd * bd.category_multiple],
    [`Momentum ×${bd.momentum_multiplier}`, row.tvl_usd * bd.category_multiple * bd.momentum_multiplier],
    [`Tokenless age ×${bd.age_multiplier}`, row.tvl_usd * bd.category_multiple * bd.momentum_multiplier * bd.age_multiplier],
    [`Chains ×${bd.chain_multiplier}`, bd.implied_value_usd],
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
      <dt>Gross implied value</dt><dd>${fmtFull(bd.implied_value_usd)}</dd>
      <dt>Net farm rate</dt><dd>${fmtNet(f.net_per_hour_usd)} · ${esc(f.verdict)}</dd>
    </dl>
    <h3>How the expected value is built</h3>
    <div class="waterfall">
      ${steps.map(([label, amt]) => `<div class="wf"><span>${esc(label)}</span><span class="track"><span class="fill" style="width:${Math.max(1.5, (amt / maxStep) * 100)}%"></span></span><span class="amt">${fmtUsd(Math.round(amt))}</span></div>`).join('')}
    </div>
    <p class="sub">Category multiple measured from ${row.breakdown.category_live_count} live-token protocol(s) in ${esc(row.category ?? 'this category')} in this snapshot; global median mcap/TVL is ${R.calibration.global_median}. Odds drivers here: ${esc(driverText)}. Odds model held-out AUC ${OM.held_out_auc}.</p>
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
        : `${fmtUsd(r.tvl_usd)} of TVL in ${esc(r.category ?? 'its category')}, priced at the category's measured ${bd.category_multiple}× multiple.`;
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
  $('calTable').innerHTML = `<table class="mini"><thead><tr><th>Category</th><th class="num">Live tokens</th><th class="num">Median mcap/TVL</th><th class="num">Multiple used</th></tr></thead><tbody>${
    R.calibration.categories.slice(0, 12).map((c) => `<tr><td>${esc(c.category)}</td><td class="num">${c.live_count}</td><td class="num">${c.median_ratio ?? '—'}</td><td class="num"><strong>${c.multiple}</strong></td></tr>`).join('')
  }</tbody></table><p>Global median across ${R.calibration.live_count} live-token protocols: <strong>${R.calibration.global_median}</strong>. Categories with no live token in the snapshot use the global median.</p>`;
  $('oddsSummary').innerHTML = `A logistic regression over six features that exist for every protocol, trained on the snapshot's own labels (${OM.positive_count} record a token, ${OM.train_count - OM.positive_count} record none). Held-out discrimination: <strong>AUC ${OM.held_out_auc}</strong> — a token-bearing protocol outranks a tokenless one ${Math.round(OM.held_out_auc * 100)}% of the time on data the model never trained on.`;
  $('oddsTable').innerHTML = `<table class="mini"><thead><tr><th>Feature</th><th class="num">Weight</th><th>Reading</th></tr></thead><tbody>${
    OM.features.map((name, j) => {
      const w = OM.weights[j];
      const reading = ['Bigger protocols launch more often', 'Faster recent growth, slightly fewer launches so far', 'Longer tokenless history, more launches', 'Missing listing date, mildly positive', 'More chains, more launches', 'Categories that launch often keep launching'][j];
      return `<tr><td>${esc(name)}</td><td class="num"><strong>${w > 0 ? '+' : ''}${w.toFixed(2)}</strong></td><td>${reading}</td></tr>`;
    }).join('')
  }</tbody></table><p>Weights are per standard deviation of each feature. Category token rate is the strongest signal; missing ages use the snapshot median (${OM.median_age_days} days) plus its own flag, so missingness is modeled, not hidden.</p>`;
  $('quintileTable').innerHTML = `<h3>Calibration on held-out data</h3><table class="mini"><thead><tr><th>Predicted-odds quintile</th><th class="num">Mean predicted</th><th class="num">Observed token rate</th><th class="num">Protocols</th></tr></thead><tbody>${
    OM.calibration_quintiles.map((q, i) => `<tr><td>${['Lowest', 'Second', 'Middle', 'Fourth', 'Highest'][i]}</td><td class="num">${fmtOdds(q.predicted)}</td><td class="num">${fmtOdds(q.observed)}</td><td class="num">${q.count}</td></tr>`).join('')
  }</tbody></table><p>Predicted and observed rates track each other after Platt recalibration — when this radar says 60%, about 60% of such peers record a token.</p>`;
  $('liveTable').innerHTML = `<table class="mini"><thead><tr><th>Protocol</th><th>Category</th><th class="num">TVL</th><th class="num">Market cap</th><th class="num">mcap/TVL</th><th class="num">7d</th></tr></thead><tbody>${
    R.live.map((r) => `<tr><td><span class="pname">${esc(r.name)}</span></td><td>${esc(r.category ?? '—')}</td><td class="num">${fmtUsd(r.tvl_usd)}</td><td class="num">${fmtUsd(r.mcap_usd)}</td><td class="num">${r.mcap_tvl_ratio ?? '—'}</td><td class="num">${fmtPct(r.change_7d)}</td></tr>`).join('')
  }</tbody></table>`;
  $('heldTable').innerHTML = `<table class="mini"><thead><tr><th>Protocol</th><th>Category</th><th class="num">TVL</th><th>Why held out</th></tr></thead><tbody>${
    R.held_out.map((r) => `<tr><td><span class="pname">${esc(r.name)}</span></td><td>${esc(r.category ?? '—')}</td><td class="num">${fmtUsd(r.tvl_usd)}</td><td>${esc(r.reason)}</td></tr>`).join('')
  }</tbody></table>`;
  $('footMeta').textContent = `Built from the sealed snapshot dated ${R.as_of} (${R.source}). ${u.board} ranked rows cover all ${u.watchlist} watchlist protocols; ${u.held_out} above-floor protocols are held out with reasons; ${u.records_token} token-bearing protocols are set aside as the calibration set.`;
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
