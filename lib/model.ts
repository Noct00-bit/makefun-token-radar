// Token Launch Radar — value model, launch-odds model and board builder.
//
// The snapshot is the only input: 758 protocols with TVL, 7-day TVL change,
// listing date, category and chains. Two measured models turn those figures
// into an expected launch value for every protocol that records no token:
//
//   gross implied = TVL x categoryMultiple x momentum x tokenlessAge x chainBreadth
//   expected value = launchOdds x gross implied        (the board ranks by this)
//
// This is a two-part model, not double counting: launchOdds estimates the
// probability that a protocol with this record launches a token, while the
// category multiple estimates what the token is worth conditional on launch
// (it is measured only from protocols whose token already trades).
//
// categoryMultiple is measured from the snapshot itself: for each category,
// the median market-cap/TVL ratio of protocols whose token already trades,
// shrunk in log space toward the global median (pseudo-count 6) and clamped
// to [0.04, 1.00]. A category with one noisy live protocol therefore stays
// near the market-wide ratio instead of inheriting that protocol's outlier.
//
//   momentum     = 1 + 0.35 * tanh(change_7d / 25)      (saturates, null -> 1)
//   tokenlessAge = 0.75 + 0.45 * (1 - exp(-ageDays/540)) (0.75 young -> 1.20 old)
//   chainBreadth = min(1.12, 1 + 0.04 * ln(chainCount))
//
// launchOdds is a logistic regression trained on the snapshot's own labels
// (416 protocols record a token, 342 record none) over six features that
// exist for every protocol: log10 TVL, tanh(7d change / 25), log1p(tokenless
// age) with missing ages set to the snapshot median plus a missing flag,
// log chain count, and the category's shrunk token rate. It is validated
// with deterministic 5-fold cross-validation (fold = slug hash) and Platt
// recalibration on the pooled held-out predictions; the held-out AUC and
// calibration quintiles ship in the data so the claim can be checked. The
// odds are a cross-sectional propensity among snapshot peers, not a forecast
// of a launch date: the snapshot records no launch dates to validate against.
//
// Each row also carries farm economics: the plan's gas and slippage cost,
// hands-on hours, and an expected reward under stated assumptions (airdrop
// pool 5% of expected value; competing farm capital $250k plus 1% of TVL;
// the plan's share is its deployed capital over that pool). Net dollars per
// hour = (expected reward - cost) / hours, with the 2.5% and 10% pool
// sensitivities beside it. Verdicts: Farm at $10/h or more, Farm small at
// $2-10/h, Watch below $2/h.
//
// No protocol name is special-cased. The same functions score every row, and
// dashboard/app.js carries the identical formulas so the page recomputes and
// displays the breakdown behind every number it shows.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export const MODEL_VERSION = 'radar-ev-2';
export const ODDS_FEATURES = [
  'log10 TVL',
  'tanh(7d change / 25)',
  'log1p(tokenless age days)',
  'age missing flag',
  'log(chain count)',
  'category token rate (shrunk)',
] as const;
export const ODDS_RATE_PSEUDO_COUNT = 8;
export const ODDS_ITERATIONS = 400;
export const ODDS_LEARNING_RATE = 0.5;
export const ODDS_L2 = 0.001;
export const AIRDROP_SHARE = 0.05;
export const FARM_CAPITAL_BASE = 250_000;
export const FARM_CAPITAL_TVL_SHARE = 0.01;
export const SLIPPAGE_RATE = 0.01;
export const VERDICT_FARM_MIN = 10;
export const VERDICT_SMALL_MIN = 2;
export const SHRINK_PSEUDO_COUNT = 6;
export const MULTIPLE_MIN = 0.04;
export const MULTIPLE_MAX = 1.0;
export const MOMENTUM_WEIGHT = 0.35;
export const MOMENTUM_SCALE = 25;
export const AGE_FLOOR = 0.75;
export const AGE_RANGE = 0.45;
export const AGE_SCALE_DAYS = 540;
export const UNKNOWN_AGE_DAYS = 365;
export const CHAIN_WEIGHT = 0.04;
export const CHAIN_CAP = 1.12;

const DAY_MS = 86_400_000;
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_PREFIXES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];
const EXCLUDED_CATEGORIES = new Set([
  'Bridge',
  'Canonical Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
  'CEX',
]);

export class SnapshotError extends Error {}

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** Records no token: no market cap, no CoinGecko id, no symbol. */
export function recordsNoToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/**
 * The visible half of the house watchlist screen: a protocol that records no
 * token and is not, on the snapshot's own fields, a wrapped/staked/bridged
 * product of a token that already trades.
 */
export function passesScreen(p: SnapshotProtocol): boolean {
  if (!recordsNoToken(p)) return false;
  if (p.category !== null && EXCLUDED_CATEGORIES.has(p.category)) return false;
  if (VERSIONED.test(p.name)) return false;
  if (WRAPPED_WORD.test(p.name)) return false;
  if (EXCHANGE_PREFIXES.some((x) => p.name.startsWith(x))) return false;
  return true;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

export interface CategoryMultiple {
  category: string;
  live_count: number;
  median_ratio: number | null;
  multiple: number;
}

export interface Calibration {
  global_median: number;
  live_count: number;
  by_category: Map<string, CategoryMultiple>;
}

/** Measure each category's mcap/TVL multiple from the snapshot's live tokens. */
export function calibrate(snapshot: Snapshot): Calibration {
  const live = snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
  const globalMedian = median(live.map((p) => p.mcap_usd! / p.tvl_usd));
  const groups = new Map<string, number[]>();
  for (const p of live) {
    const key = p.category ?? 'Uncategorized';
    const list = groups.get(key) ?? [];
    list.push(p.mcap_usd! / p.tvl_usd);
    groups.set(key, list);
  }
  const byCategory = new Map<string, CategoryMultiple>();
  for (const [category, ratios] of groups) {
    const med = median(ratios);
    const shrunk = Math.exp(
      (ratios.length * Math.log(med) + SHRINK_PSEUDO_COUNT * Math.log(globalMedian)) /
        (ratios.length + SHRINK_PSEUDO_COUNT),
    );
    byCategory.set(category, {
      category,
      live_count: ratios.length,
      median_ratio: round4(med),
      multiple: round4(Math.min(MULTIPLE_MAX, Math.max(MULTIPLE_MIN, shrunk))),
    });
  }
  return { global_median: round4(globalMedian), live_count: live.length, by_category: byCategory };
}

export function categoryMultiple(cal: Calibration, category: string | null): CategoryMultiple {
  const found = cal.by_category.get(category ?? 'Uncategorized');
  if (found) return found;
  return {
    category: category ?? 'Uncategorized',
    live_count: 0,
    median_ratio: null,
    multiple: round4(Math.min(MULTIPLE_MAX, Math.max(MULTIPLE_MIN, cal.global_median))),
  };
}

export interface OddsModel {
  weights: number[];
  bias: number;
  feature_mean: number[];
  feature_sd: number[];
  platt_a: number;
  platt_b: number;
  median_age_days: number;
  global_token_rate: number;
  category_rates: Record<string, number>;
  held_out_auc: number;
  train_count: number;
  positive_count: number;
  calibration_quintiles: { predicted: number; observed: number; count: number }[];
}

function slugFold(slug: string): number {
  let h = 0;
  for (let i = 0; i < slug.length; i++) h = (h * 31 + slug.charCodeAt(i)) % 1_000_003;
  return h % 5;
}

function medianAgeOf(protocols: SnapshotProtocol[], asOf: string): number {
  const ages = protocols.map((p) => ageDays(asOf, p.listed_at)).filter((a): a is number => a !== null);
  return ages.length ? median(ages) : UNKNOWN_AGE_DAYS;
}

function categoryRates(protocols: SnapshotProtocol[]): { global: number; byCategory: Map<string, number> } {
  const global = protocols.filter((p) => !recordsNoToken(p)).length / Math.max(1, protocols.length);
  const counts = new Map<string, { n: number; k: number }>();
  for (const p of protocols) {
    const key = p.category ?? 'Uncategorized';
    const c = counts.get(key) ?? { n: 0, k: 0 };
    c.n++;
    if (!recordsNoToken(p)) c.k++;
    counts.set(key, c);
  }
  const byCategory = new Map<string, number>();
  for (const [key, c] of counts)
    byCategory.set(key, (c.k + ODDS_RATE_PSEUDO_COUNT * global) / (c.n + ODDS_RATE_PSEUDO_COUNT));
  return { global, byCategory };
}

function oddsFeatures(p: SnapshotProtocol, asOf: string, medianAge: number, rates: Map<string, number>, globalRate: number): number[] {
  const age = ageDays(asOf, p.listed_at);
  return [
    Math.log10(Math.max(1, p.tvl_usd)),
    Math.tanh((p.change_7d ?? 0) / MOMENTUM_SCALE),
    Math.log1p(age ?? medianAge),
    age === null ? 1 : 0,
    Math.log(Math.max(1, p.chains.length)),
    rates.get(p.category ?? 'Uncategorized') ?? globalRate,
  ];
}

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

function trainLogistic(X: number[][], y: number[]): { weights: number[]; bias: number; mean: number[]; sd: number[] } {
  const m = X[0]!.length;
  const mean = Array.from({ length: m }, (_, j) => X.reduce((s, x) => s + x[j]!, 0) / X.length);
  const sd = Array.from({ length: m }, (_, j) => {
    const v = Math.sqrt(X.reduce((s, x) => s + (x[j]! - mean[j]!) ** 2, 0) / X.length);
    return v > 0 ? v : 1;
  });
  const Z = X.map((x) => x.map((v, j) => (v - mean[j]!) / sd[j]!));
  const w = new Array(m).fill(0);
  let b = 0;
  for (let iter = 0; iter < ODDS_ITERATIONS; iter++) {
    const gw = new Array(m).fill(0);
    let gb = 0;
    for (let i = 0; i < Z.length; i++) {
      const s = b + Z[i]!.reduce((acc, z, j) => acc + w[j]! * z, 0);
      const e = sigmoid(s) - y[i]!;
      for (let j = 0; j < m; j++) gw[j] += e * Z[i]![j]!;
      gb += e;
    }
    for (let j = 0; j < m; j++) w[j] -= ODDS_LEARNING_RATE * (gw[j]! / Z.length + ODDS_L2 * w[j]!);
    b -= ODDS_LEARNING_RATE * (gb / Z.length);
  }
  return { weights: w, bias: b, mean, sd };
}

function logisticPredict(model: { weights: number[]; bias: number; mean: number[]; sd: number[] }, x: number[]): number {
  return sigmoid(model.bias + model.weights.reduce((s, w, j) => s + (w * (x[j]! - model.mean[j]!)) / model.sd[j]!, 0));
}

function aucOf(pairs: { score: number; label: number }[]): number {
  const pos = pairs.filter((p) => p.label === 1).map((p) => p.score);
  const neg = pairs.filter((p) => p.label === 0).map((p) => p.score).sort((a, b) => a - b);
  if (!pos.length || !neg.length) return 0.5;
  let wins = 0;
  for (const x of pos) {
    let lo = 0;
    let hi = 0;
    for (const n of neg) {
      if (n < x) lo++;
      else if (n === x) hi++;
    }
    wins += lo + 0.5 * hi;
  }
  return wins / (pos.length * neg.length);
}

/**
 * Train the launch-odds model on the snapshot's own labels with 5-fold
 * cross-validation and Platt recalibration. Deterministic: fixed folds,
 * fixed iterations, no randomness.
 */
export function trainOdds(snapshot: Snapshot): OddsModel {
  const all = snapshot.protocols;
  const label = (p: SnapshotProtocol): number => (recordsNoToken(p) ? 0 : 1);
  const heldOut: { score: number; label: number }[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const train = all.filter((p) => slugFold(p.slug) !== fold);
    const test = all.filter((p) => slugFold(p.slug) === fold);
    const medAge = medianAgeOf(train, snapshot.as_of);
    const rates = categoryRates(train);
    const model = trainLogistic(
      train.map((p) => oddsFeatures(p, snapshot.as_of, medAge, rates.byCategory, rates.global)),
      train.map(label),
    );
    for (const p of test)
      heldOut.push({
        score: logisticPredict(model, oddsFeatures(p, snapshot.as_of, medAge, rates.byCategory, rates.global)),
        label: label(p),
      });
  }
  const auc = aucOf(heldOut);
  // Platt recalibration on the pooled held-out predictions: p' = sigmoid(a*logit(p)+b).
  const logits = heldOut.map((h) => {
    const c = Math.min(0.999, Math.max(0.001, h.score));
    return Math.log(c / (1 - c));
  });
  const platt = trainLogistic(
    logits.map((l) => [l]),
    heldOut.map((h) => h.label),
  );
  const plattA = platt.weights[0]! / platt.sd[0]!;
  const plattB = platt.bias - (platt.weights[0]! * platt.mean[0]!) / platt.sd[0]!;
  const recalibrated = heldOut.map((h) => {
    const c = Math.min(0.999, Math.max(0.001, h.score));
    return { score: sigmoid(plattA * Math.log(c / (1 - c)) + plattB), label: h.label };
  });
  const sorted = [...recalibrated].sort((a, b) => a.score - b.score);
  const quintiles = Array.from({ length: 5 }, (_, q) => {
    const chunk = sorted.slice(Math.floor((q * sorted.length) / 5), Math.floor(((q + 1) * sorted.length) / 5));
    return {
      predicted: round4(chunk.reduce((s, c) => s + c.score, 0) / chunk.length),
      observed: round4(chunk.reduce((s, c) => s + c.label, 0) / chunk.length),
      count: chunk.length,
    };
  });
  const medAge = medianAgeOf(all, snapshot.as_of);
  const rates = categoryRates(all);
  const final = trainLogistic(
    all.map((p) => oddsFeatures(p, snapshot.as_of, medAge, rates.byCategory, rates.global)),
    all.map(label),
  );
  const categoryRatesOut: Record<string, number> = {};
  for (const [k, v] of [...rates.byCategory.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) categoryRatesOut[k] = round4(v);
  return {
    weights: final.weights.map(round4),
    bias: round4(final.bias),
    feature_mean: final.mean.map(round4),
    feature_sd: final.sd.map(round4),
    platt_a: round4(plattA),
    platt_b: round4(plattB),
    median_age_days: medAge,
    global_token_rate: round4(rates.global),
    category_rates: categoryRatesOut,
    held_out_auc: round4(auc),
    train_count: all.length,
    positive_count: all.filter((p) => label(p) === 1).length,
    calibration_quintiles: quintiles,
  };
}

/** Launch odds for one protocol under a trained model (Platt-recalibrated). */
export function launchOdds(p: SnapshotProtocol, asOf: string, odds: OddsModel): number {
  const rates = new Map(Object.entries(odds.category_rates));
  const x = oddsFeatures(p, asOf, odds.median_age_days, rates, odds.global_token_rate);
  const raw = logisticPredict(
    { weights: odds.weights, bias: odds.bias, mean: odds.feature_mean, sd: odds.feature_sd },
    x,
  );
  const c = Math.min(0.999, Math.max(0.001, raw));
  return round4(sigmoid(odds.platt_a * Math.log(c / (1 - c)) + odds.platt_b));
}

export interface FarmEconomics {
  capital_usd: number;
  deployed_usd: number;
  hold_days: number;
  weeks: number;
  cost_usd: number;
  hours: number;
  farm_capital_assumed_usd: number;
  user_share: number;
  expected_reward_usd: number;
  net_per_hour_usd: number;
  net_per_hour_low_usd: number;
  net_per_hour_high_usd: number;
  verdict: 'Farm' | 'Farm small' | 'Watch';
}

const round2 = (n: number): number => Math.round(n * 100) / 100;

export function farmEconomics(p: SnapshotProtocol, age: number | null, expectedValueUsd: number): FarmEconomics {
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const weeks = Math.ceil(hold / 7);
  const multichain = p.chains.length >= 3;
  const deployed = capital * (multichain ? 1.5 : 1);
  const gas = 3 + (capital >= 150 ? 8 : 4) + 2 * weeks + (multichain ? 4 : 0);
  const cost = round2(gas + SLIPPAGE_RATE * deployed);
  const hours = round2((10 + 15 + 10 * weeks + (multichain ? 15 : 0) + 10) / 60);
  const farmCapital = Math.round(FARM_CAPITAL_BASE + FARM_CAPITAL_TVL_SHARE * p.tvl_usd);
  const userShare = deployed / (deployed + farmCapital);
  const netAt = (share: number): number => round2((expectedValueUsd * share * userShare - cost) / hours);
  const net = netAt(AIRDROP_SHARE);
  return {
    capital_usd: capital,
    deployed_usd: deployed,
    hold_days: hold,
    weeks,
    cost_usd: cost,
    hours,
    farm_capital_assumed_usd: farmCapital,
    user_share: Math.round(userShare * 1e6) / 1e6,
    expected_reward_usd: round2(expectedValueUsd * AIRDROP_SHARE * userShare),
    net_per_hour_usd: net,
    net_per_hour_low_usd: netAt(AIRDROP_SHARE / 2),
    net_per_hour_high_usd: netAt(AIRDROP_SHARE * 2),
    verdict: net >= VERDICT_FARM_MIN ? 'Farm' : net >= VERDICT_SMALL_MIN ? 'Farm small' : 'Watch',
  };
}

export interface ValueBreakdown {
  category_multiple: number;
  category_live_count: number;
  momentum_multiplier: number;
  age_multiplier: number;
  chain_multiplier: number;
  age_days: number | null;
  implied_value_usd: number;
}

export function valueBreakdown(p: SnapshotProtocol, asOf: string, cal: Calibration): ValueBreakdown {
  const cat = categoryMultiple(cal, p.category);
  const momentum = p.change_7d === null ? 1 : 1 + MOMENTUM_WEIGHT * Math.tanh(p.change_7d / MOMENTUM_SCALE);
  const age = ageDays(asOf, p.listed_at);
  const ageForModel = age ?? UNKNOWN_AGE_DAYS;
  const ageMult = AGE_FLOOR + AGE_RANGE * (1 - Math.exp(-ageForModel / AGE_SCALE_DAYS));
  const chainMult = Math.min(CHAIN_CAP, 1 + CHAIN_WEIGHT * Math.log(Math.max(1, p.chains.length)));
  const implied = Math.max(1, Math.round(p.tvl_usd * cat.multiple * momentum * ageMult * chainMult));
  return {
    category_multiple: cat.multiple,
    category_live_count: cat.live_count,
    momentum_multiplier: round4(momentum),
    age_multiplier: round4(ageMult),
    chain_multiplier: round4(chainMult),
    age_days: age,
    implied_value_usd: implied,
  };
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;

export function signalTags(p: SnapshotProtocol, age: number | null, onWatchlist: boolean, odds: number): string[] {
  const tags: string[] = [];
  if (onWatchlist) tags.push('Watchlist');
  else tags.push('Early');
  if (odds >= 0.6) tags.push('High odds');
  else if (odds < 0.2) tags.push('Long shot');
  if (p.change_7d !== null && p.change_7d >= 10) tags.push('Momentum+');
  if (p.change_7d !== null && p.change_7d <= -10) tags.push('Cooling');
  if (age !== null && age >= 730) tags.push('Overdue');
  if (age !== null && age < 180) tags.push('New');
  if (p.chains.length >= 8) tags.push('Multichain');
  return tags;
}

function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 1_000_000_000) return 250;
  if (p.tvl_usd >= 200_000_000) return 150;
  if (p.tvl_usd >= 50_000_000) return 100;
  return 50;
}

function holdDaysFor(age: number | null): number {
  if (age === null) return 45;
  if (age < 180) return 60;
  if (age < 540) return 45;
  return 30;
}

function mainAction(p: SnapshotProtocol, capital: number): string {
  const c = (p.category ?? '').toLowerCase();
  const chain = p.chains[0] ?? 'its main chain';
  const n = p.name;
  if (c.includes('risk curator') || c.includes('allocator') || c.includes('liquidity manager'))
    return `Deposit $${capital} of USDC into a ${n} curated vault on ${chain}, pick the vault with the longest track record, and keep the vault shares in the farm wallet`;
  if (c.includes('lend') || c.includes('uncollateralized'))
    return `Supply $${capital} of USDC to ${n} on ${chain}, then borrow a small amount against it and repay within a week so both sides of the market record activity`;
  if (c.includes('cdp') || c.includes('stablecoin') || c.includes('dual-token'))
    return `Deposit $${capital} of collateral on ${n} (${chain}), mint its stable asset, and hold the minted balance instead of selling it`;
  if (c.includes('dex') || c.includes('farm') || c.includes('leveraged'))
    return `Provide $${capital} of liquidity to ${n}'s deepest pool on ${chain}, favouring a stable pair so impermanent loss stays small while the position ages`;
  if (c.includes('derivative') || c.includes('perpetual') || c.includes('basis') || c.includes('options'))
    return `Deposit $${capital} of USDC margin on ${n} (${chain}) and run one small delta-neutral position: a long spot leg hedged by an equal short, rebalanced weekly`;
  if (c.includes('yield') || c.includes('aggregator'))
    return `Deposit $${capital} of USDC into ${n}'s main yield vault on ${chain} and leave auto-compounding on so the balance and the holding period both grow`;
  if (c.includes('rwa'))
    return `Mint $${capital} of ${n}'s tokenised yield asset on ${chain} and hold it through at least one full yield cycle before judging the position`;
  if (c.includes('prediction'))
    return `Fund the farm wallet with $${capital} and place two or three small, well-priced positions on ${n} markets rather than one large bet`;
  if (c.includes('restak') || c.includes('staking pool') || c.includes('collateral'))
    return `Stake $${capital} of the staking asset through ${n} on ${chain} and keep the receipt token in the farm wallet for the whole hold`;
  if (c.includes('btc'))
    return `Deposit $${capital} worth of BTC exposure through ${n} on ${chain} using its native route, and keep the receipt position open`;
  if (c.includes('chain'))
    return `Bridge $${capital} of USDC onto ${n}, make one swap and one liquidity deposit there, and leave the funds on-chain for the hold period`;
  return `Deposit $${capital} of USDC into ${n} on ${chain} through its main product and keep the position open for the full hold`;
}

function weeklyAction(p: SnapshotProtocol): string {
  const c = (p.category ?? '').toLowerCase();
  if (c.includes('dex')) return 'Once a week, add or remove a small amount of liquidity and make one swap, so the wallet shows recurring, human-paced activity';
  if (c.includes('lend')) return 'Once a week, top up the supply by a few dollars or adjust the borrow, so the position stays active across snapshots';
  if (c.includes('derivative') || c.includes('basis')) return 'Once a week, rebalance the hedge back to neutral and log the funding paid or received, so the position survives without attention between checks';
  if (c.includes('curator') || c.includes('allocator') || c.includes('yield')) return 'Once a week, check the vault allocation and claim or compound any rewards the vault itself pays, without withdrawing principal';
  return 'Once a week, repeat the core action at small size: a deposit, a swap or a vote, so activity spans more than one snapshot';
}

const fmtMoney = (n: number): string =>
  n >= 1000 ? `$${Math.round(n).toLocaleString('en-US')}` : `$${n.toFixed(n % 1 === 0 ? 0 : 2)}`;

/**
 * Concrete farm steps per protocol, derived from its own category, chains,
 * TVL, age, 7-day momentum and farm economics. Every step states its cost
 * and time, and the verdict step shows the arithmetic behind the verdict.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null, econ: FarmEconomics, odds: number): string[] {
  const capital = econ.capital_usd;
  const hold = econ.hold_days;
  const chain = p.chains[0] ?? 'its main chain';
  const gas = capital >= 150 ? 8 : 4;
  const steps: string[] = [
    `Create a fresh farm wallet used only for ${p.name}, fund it with $${capital + 20} on ${chain}, and keep the seed phrase offline; never farm from a wallet that holds savings, and never reuse this wallet for another protocol's points. Cost: $${capital + 20} funded, under $3 of gas. Time: 10 minutes.`,
    `${mainAction(p, capital)}. Cost: $${capital} of capital plus about $${gas} of gas. Time: 15 minutes to set up.`,
    `${weeklyAction(p)} — ${econ.weeks} weekly actions across the ${hold}-day hold, on different weekdays so the pattern reads as a person, not a script. Cost: about $2 of gas per weekly action, $${2 * econ.weeks} in total. Time: 10 minutes a week.`,
  ];
  if (p.chains.length >= 3) {
    steps.push(
      `After two weeks, repeat the main action at half size ($${Math.round(capital / 2)}) on ${p.chains[1]}, so the wallet shows activity on two of ${p.name}'s ${p.chains.length} chains; bridge only through the protocol's own route. Cost: $${Math.round(capital / 2)} of capital plus about $4 of gas. Time: 15 minutes.`,
    );
  }
  steps.push(
    `Hold every position for at least ${hold} days before withdrawing, so the activity is present in more than one snapshot a points program might take; if a points page exists, check the wallet is credited after the first week and fix the action if it is not. Cost: the $${econ.deployed_usd} stays deployed and earns whatever the position itself pays. Time: ${hold} days, plus a 5-minute credit check.`,
  );
  if (p.change_7d !== null && p.change_7d <= -10) {
    steps.push(
      `Risk check: ${p.name}'s TVL fell ${Math.abs(p.change_7d).toFixed(1)}% in the last 7 days, so halve the position if TVL falls another 10% and recheck the thesis before adding. Cost: nothing to check; halving returns about $${Math.round(capital / 2)}. Time: 10 minutes.`,
    );
  } else if (p.change_7d !== null && p.change_7d >= 15) {
    steps.push(
      `Momentum check: ${p.name}'s TVL rose ${p.change_7d.toFixed(1)}% in 7 days, so set the position now rather than waiting, but do not chase size beyond the $${capital} plan. Cost: no extra cost beyond the planned deposit. Time: 5 minutes.`,
    );
  }
  const verdictWord = econ.verdict === 'Farm' ? 'FARM' : econ.verdict === 'Farm small' ? 'FARM SMALL' : 'WATCH ONLY';
  steps.push(
    `Verdict from the numbers: launch odds ${Math.round(odds * 100)}% give this plan an expected reward of about ${fmtMoney(econ.expected_reward_usd)} against ${fmtMoney(econ.cost_usd)} of gas and slippage over ${econ.hours} hours of work — about $${econ.net_per_hour_usd.toFixed(2)} per hour, rating it ${verdictWord}. Assumes an airdrop pool of 5% of expected value and competing farm capital of ${fmtMoney(econ.farm_capital_assumed_usd)}; at a 2.5% pool $${econ.net_per_hour_low_usd.toFixed(2)}/h, at 10% $${econ.net_per_hour_high_usd.toFixed(2)}/h. Cost: the ${fmtMoney(econ.cost_usd)} already counted. Time: none beyond the steps above.`,
  );
  steps.push(
    `Log the wallet, dates, amounts and transaction hashes, and check only ${p.name}'s own published rewards or points page for a claim; never pay a fee or sign an approval to claim. Cost: nothing, and a real claim never asks for payment. Time: 10 minutes at the end of the hold.`,
  );
  return steps.map((s) => (s.length > 600 ? `${s.slice(0, 596)}...` : s));
}

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  token_status: 'records-no-token';
  on_watchlist: boolean;
  age_days: number | null;
  /** Expected value: launch odds x gross implied. The board ranks by this. */
  implied_value_usd: number;
  gross_implied_value_usd: number;
  launch_odds: number;
  breakdown: ValueBreakdown;
  farm: FarmEconomics;
  tags: string[];
  farm_steps: string[];
}

export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
  mcap_tvl_ratio: number | null;
}

export interface HeldOutRow {
  slug: string;
  name: string;
  category: string | null;
  tvl_usd: number;
  reason: string;
}

export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  universe: {
    protocols: number;
    records_token: number;
    records_no_token: number;
    screened_out: number;
    candidates: number;
    watchlist: number;
    early: number;
    held_out: number;
    board: number;
  };
  calibration: {
    global_median: number;
    live_count: number;
    categories: CategoryMultiple[];
  };
  odds_model: OddsModel & { features: string[] };
  rows: BoardRow[];
  live: LiveRow[];
  held_out: HeldOutRow[];
}

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const cal = calibrate(snapshot);
  const odds = trainOdds(snapshot);
  const watchlistSet = new Set(snapshot.watchlist);
  const bySlug = new Map(snapshot.protocols.map((p) => [p.slug, p]));

  const chosen = new Map<string, SnapshotProtocol>();
  for (const slug of snapshot.watchlist) {
    const p = bySlug.get(slug);
    if (p) chosen.set(slug, p);
  }
  // Early radar: every below-floor protocol that passes the visible screen.
  for (const p of snapshot.protocols) {
    if (!chosen.has(p.slug) && p.tvl_usd < snapshot.floor_usd && passesScreen(p)) chosen.set(p.slug, p);
  }
  // Above the floor but not on the watchlist: the house screen removed these
  // using a parent-protocol record the snapshot does not carry, so they are
  // shown held out of the ranking rather than ranked on incomplete evidence.
  const heldOut: HeldOutRow[] = snapshot.protocols
    .filter((p) => p.tvl_usd >= snapshot.floor_usd && !watchlistSet.has(p.slug) && passesScreen(p))
    .sort((a, b) => b.tvl_usd - a.tvl_usd)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      tvl_usd: p.tvl_usd,
      reason: 'Above the $50M floor but not on the house watchlist; the house screen used a parent record this snapshot does not carry, so it is held out of the ranking.',
    }));

  const scored = [...chosen.values()].map((p) => {
    const bd = valueBreakdown(p, snapshot.as_of, cal);
    const o = launchOdds(p, snapshot.as_of, odds);
    const ev = Math.max(1, Math.round(bd.implied_value_usd * o));
    return { p, bd, odds: o, ev, farm: farmEconomics(p, bd.age_days, ev) };
  });
  scored.sort((a, b) => b.ev - a.ev || (a.p.slug < b.p.slug ? -1 : 1));
  const board: BoardRow[] = scored.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    listed_at: s.p.listed_at,
    token_status: 'records-no-token',
    on_watchlist: watchlistSet.has(s.p.slug),
    age_days: s.bd.age_days,
    implied_value_usd: s.ev,
    gross_implied_value_usd: s.bd.implied_value_usd,
    launch_odds: s.odds,
    breakdown: s.bd,
    farm: s.farm,
    tags: signalTags(s.p, s.bd.age_days, watchlistSet.has(s.p.slug), s.odds),
    farm_steps: farmSteps(s.p, s.bd.age_days, s.farm, s.odds),
  }));

  const live: LiveRow[] = snapshot.protocols
    .filter((p) => !recordsNoToken(p))
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, 18)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
      mcap_tvl_ratio: p.mcap_usd !== null && p.tvl_usd > 0 ? round4(p.mcap_usd / p.tvl_usd) : null,
    }));

  const noToken = snapshot.protocols.filter(recordsNoToken).length;
  const candidates = snapshot.protocols.filter(passesScreen).length;
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    universe: {
      protocols: snapshot.protocols.length,
      records_token: snapshot.protocols.length - noToken,
      records_no_token: noToken,
      screened_out: noToken - candidates,
      candidates,
      watchlist: snapshot.watchlist.length,
      early: board.filter((r) => !r.on_watchlist).length,
      held_out: heldOut.length,
      board: board.length,
    },
    calibration: {
      global_median: cal.global_median,
      live_count: cal.live_count,
      categories: [...cal.by_category.values()].sort((a, b) => b.live_count - a.live_count || (a.category < b.category ? -1 : 1)),
    },
    odds_model: { ...odds, features: [...ODDS_FEATURES] },
    rows: board,
    live,
    held_out: heldOut,
  };
  return { board, radar };
}

export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) return `board holds ${board.length} rows`;
  const slugs = new Set(board.map((r) => r.slug));
  if (slugs.size !== board.length) return 'a slug appears twice';
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `board misses watchlist slugs: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++)
    if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i}`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd)
    return 'every row shares one implied value';
  for (const r of board) {
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 100_000_000_000_000)
      return `${r.slug} implied value ${r.implied_value_usd}`;
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const s of r.farm_steps) if (s.trim().length < 20 || s.trim().length > 600) return `${r.slug} farm step of ${s.length} chars`;
  }
  return null;
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot is not an object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string') throw new SnapshotError('snapshot has no as_of');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot has no source');
  if (typeof o.floor_usd !== 'number' || o.floor_usd <= 0) throw new SnapshotError('snapshot has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot has no protocols');
  if (!Array.isArray(o.watchlist)) throw new SnapshotError('snapshot has no watchlist');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null) throw new SnapshotError(`protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number')
      throw new SnapshotError(`protocol ${i} lacks slug, name or TVL`);
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
