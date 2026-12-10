// Token Launch Radar — value model, launch-odds model and board builder.
//
// The snapshot is the only input: 758 protocols with TVL, 7-day TVL change,
// listing date, category and chains. Two measured models turn those figures
// into an expected launch value for every protocol that records no token:
//
//   gross implied  = TVL x sizeCurveMultiple x momentum
//   expected value = launchOdds x gross implied        (the board ranks by this)
//
// This is a two-part model, not double counting: launchOdds estimates the
// probability that a protocol with this record launches a token, while the
// size-curve multiple estimates what the token is worth conditional on
// launch (it is measured only from protocols whose token already trades).
//
// The multiple is a Huber size curve fitted on the 128 live-token protocols:
// log(mcap/TVL) = a + b*(log10 TVL - median log10 TVL) + category offset,
// offsets shrunk at tau=12, prediction clamped to [0.04, 1.00]. Live-token
// mcap/TVL falls with size (the fit puts token mcap at roughly TVL^0.54), so
// a size-blind category median systematically overvalues large protocols and
// undervalues small ones. The curve is validated three ways at build time —
// repeated 5-fold CV, leave-one-category-out, and age splits both directions —
// against the previous category-median baseline, and the table ships in the
// data. Momentum (1 + 0.35*tanh(change_7d/25)) is kept as an explicitly
// labeled timing assumption; tokenless-age and chain-breadth multipliers
// were dropped from gross value because held-out tests showed no measured
// value effect and they double-count odds features.
//
// launchOdds is a ridge logistic regression (Newton, lambda=10) trained on
// the snapshot's own labels (416 protocols record a token, 342 record none)
// over 28 features: five base figures, the leave-one-out shrunk category
// token rate, eight peer features (within-category percentiles and median
// deviations, global fallback for thin categories), eight chain-identity
// flags plus two chain-count flags, and four structural name flags. Every
// peer statistic is leave-one-out: a row never sees its own label through
// its category rate, percentiles or medians, in training or in scoring.
// Validated with deterministic 5-fold cross-validation (fold = slug hash)
// and Platt recalibration on the pooled held-out predictions; held-out AUC,
// Brier score and calibration quintiles ship in the data beside the previous
// six-feature model's scores on the same folds. The odds are a
// cross-sectional propensity among snapshot peers, not a forecast of a
// launch date: the snapshot records no launch dates to validate against.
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

export const MODEL_VERSION = 'radar-ev-3';
export const ODDS_RATE_PSEUDO_COUNT = 8;
/** Ridge strength for the Newton logistic trainer (fixed, stated). */
export const ODDS_LAMBDA = 10;
export const ODDS_NEWTON_ITERATIONS = 30;
export const AIRDROP_SHARE = 0.05;
export const FARM_CAPITAL_BASE = 250_000;
export const FARM_CAPITAL_TVL_SHARE = 0.01;
export const SLIPPAGE_RATE = 0.01;
export const VERDICT_FARM_MIN = 10;
export const VERDICT_SMALL_MIN = 2;
export const SHRINK_PSEUDO_COUNT = 6;
/** Category-offset shrinkage for the Huber size curve. */
export const VALUE_OFFSET_TAU = 12;
export const VALUE_HUBER_ITERATIONS = 60;
export const MULTIPLE_MIN = 0.04;
export const MULTIPLE_MAX = 1.0;
export const MOMENTUM_WEIGHT = 0.35;
export const MOMENTUM_SCALE = 25;
export const UNKNOWN_AGE_DAYS = 365;

/** The 28 odds feature names; chain flags are named from the snapshot's top chains. */
export function oddsFeatureNames(topChains: string[]): string[] {
  return [
    'log10 TVL',
    'tanh(7d change / 25)',
    'log1p(tokenless age days)',
    'age missing flag',
    'log(chain count)',
    'category token rate (leave-one-out, shrunk)',
    'TVL percentile in category',
    'age percentile in category',
    'momentum percentile in category',
    'chain-count percentile in category',
    'log category size',
    'log TVL deviation from category median',
    'momentum deviation from category median',
    'log age deviation from category median',
    ...topChains.map((c) => `on ${c}`),
    '3+ chains',
    '8+ chains',
    'versioned name',
    'wrapped/staked wording',
    'exchange prefix',
    'excluded category',
  ];
}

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

export interface CategoryOffset {
  category: string;
  live_count: number;
  /** Additive offset on log(mcap/TVL), shrunk at tau=12. */
  offset: number;
  /** exp(offset): the multiplicative category factor on the multiple. */
  factor: number;
}

export interface ValueCvScheme {
  v3_mae: number;
  v3_rmse: number;
  v3_r2: number;
  baseline_mae: number;
  baseline_rmse: number;
  baseline_r2: number;
}

export interface ValueModel {
  /** Intercept of log(mcap/TVL) at the median log10 TVL. */
  a: number;
  /** Slope on (log10 TVL - median log10 TVL). */
  b: number;
  median_log10_tvl: number;
  /** Implied scaling: token mcap grows as TVL^exponent. */
  exponent: number;
  live_count: number;
  global_median_ratio: number;
  offsets: CategoryOffset[];
  /** The 128 live-token points behind the fit, for the size-curve chart. */
  live_points: { x: number; y: number }[];
  cv: {
    five_fold: ValueCvScheme;
    leave_one_category_out: ValueCvScheme;
    age_old_to_young: ValueCvScheme;
    age_young_to_old: ValueCvScheme;
  };
}

interface LivePoint {
  p: SnapshotProtocol;
  logtvl: number;
  lr: number;
  cat: string;
  age: number | null;
}

function livePoints(snapshot: Snapshot): LivePoint[] {
  return snapshot.protocols
    .filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0)
    .map((p) => ({
      p,
      logtvl: Math.log10(Math.max(1, p.tvl_usd)),
      lr: Math.log(p.mcap_usd! / p.tvl_usd),
      cat: p.category ?? 'Uncategorized',
      age: ageDays(snapshot.as_of, p.listed_at),
    }));
}

/** Gaussian elimination with partial pivoting (the spike's solver). */
function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r]![c]!) > Math.abs(M[piv]![c]!)) piv = r;
    if (Math.abs(M[piv]![c]!) < 1e-12) M[piv]![c] = 1e-12;
    [M[c], M[piv]] = [M[piv]!, M[c]!];
    const pv = M[c]![c]!;
    for (let r = 0; r < n; r++) {
      if (r !== c && M[r]![c]! !== 0) {
        const f = M[r]![c]! / pv;
        for (let k = c; k <= n; k++) M[r]![k]! -= f * M[c]![k]!;
      }
    }
  }
  return M.map((row, i) => row[n]! / row[i]!);
}

interface HuberFit {
  a: number;
  b: number;
  medianLogTvl: number;
  offsets: Map<string, number>;
}

/**
 * Huber IRLS fit of log(mcap/TVL) on log10 TVL with shrunk category offsets,
 * alternating weighted least squares for [a, b] with offset updates.
 */
function fitHuber(train: LivePoint[], tau: number): HuberFit {
  const medTvl = median(train.map((t) => t.logtvl));
  const gmed = median(train.map((t) => t.lr));
  let beta = [gmed, 0];
  const offs = new Map<string, number>();
  const offOf = (cat: string): number => offs.get(cat) ?? 0;
  for (let iter = 0; iter < VALUE_HUBER_ITERATIONS; iter++) {
    const resid = train.map((t) => t.lr - (beta[0]! + beta[1]! * (t.logtvl - medTvl) + offOf(t.cat)));
    const medResid = median(resid);
    const mad = median(resid.map((r) => Math.abs(r - medResid))) || 0.1;
    const delta = 1.345 * 1.4826 * mad;
    const W = resid.map((r) => Math.min(1, delta / Math.max(1e-9, Math.abs(r))));
    const A = [
      [0, 0],
      [0, 0],
    ];
    const v = [0, 0];
    train.forEach((t, i) => {
      const f = [1, t.logtvl - medTvl];
      const target = t.lr - offOf(t.cat);
      for (let a = 0; a < 2; a++) {
        v[a]! += W[i]! * f[a]! * target;
        for (let b = 0; b < 2; b++) A[a]![b]! += W[i]! * f[a]! * f[b]!;
      }
    });
    A[0]![0]! += 1e-6;
    A[1]![1]! += 1e-6;
    beta = solveLinear(A, v);
    const byCat = new Map<string, { sw: number; swr: number; n: number }>();
    train.forEach((t, i) => {
      const r = t.lr - (beta[0]! + beta[1]! * (t.logtvl - medTvl));
      const c = byCat.get(t.cat) ?? { sw: 0, swr: 0, n: 0 };
      c.sw += W[i]!;
      c.swr += W[i]! * r;
      c.n++;
      byCat.set(t.cat, c);
    });
    for (const [cat, c] of byCat) offs.set(cat, (c.swr / c.sw) * (c.n / (c.n + tau)));
  }
  return { a: beta[0]!, b: beta[1]!, medianLogTvl: medTvl, offsets: offs };
}

function huberPredictLog(fit: HuberFit, logtvl: number, cat: string): number {
  const v = fit.a + fit.b * (logtvl - fit.medianLogTvl) + (fit.offsets.get(cat) ?? 0);
  return Math.min(Math.log(MULTIPLE_MAX), Math.max(Math.log(MULTIPLE_MIN), v));
}

/** The previous model, kept as the CV baseline: shrunk category median multiple. */
function fitMedianBaseline(train: LivePoint[]): { gmed: number; byCat: Map<string, number> } {
  const gmed = median(train.map((t) => t.lr));
  const groups = new Map<string, number[]>();
  for (const t of train) {
    const list = groups.get(t.cat) ?? [];
    list.push(t.lr);
    groups.set(t.cat, list);
  }
  const byCat = new Map<string, number>();
  for (const [cat, lrs] of groups)
    byCat.set(cat, (lrs.length * median(lrs) + SHRINK_PSEUDO_COUNT * gmed) / (lrs.length + SHRINK_PSEUDO_COUNT));
  return { gmed, byCat };
}

function baselinePredictLog(model: { gmed: number; byCat: Map<string, number> }, cat: string): number {
  const v = model.byCat.get(cat) ?? model.gmed;
  return Math.min(Math.log(MULTIPLE_MAX), Math.max(Math.log(MULTIPLE_MIN), v));
}

function valueMetrics(preds: number[], actual: number[]): { mae: number; rmse: number; r2: number } {
  const n = actual.length;
  const mae = preds.reduce((s, p, i) => s + Math.abs(p - actual[i]!), 0) / n;
  const rmse = Math.sqrt(preds.reduce((s, p, i) => s + (p - actual[i]!) ** 2, 0) / n);
  const ybar = actual.reduce((s, y) => s + y, 0) / n;
  const sst = actual.reduce((s, y) => s + (y - ybar) ** 2, 0);
  const r2 = sst > 0 ? 1 - preds.reduce((s, p, i) => s + (p - actual[i]!) ** 2, 0) / sst : 0;
  return { mae, rmse, r2 };
}

/** Deterministic PRNG (mulberry32) so the CV folds are reproducible. */
function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function schemeFrom(v3: { mae: number; rmse: number; r2: number }, base: { mae: number; rmse: number; r2: number }): ValueCvScheme {
  return {
    v3_mae: round4(v3.mae),
    v3_rmse: round4(v3.rmse),
    v3_r2: round4(v3.r2),
    baseline_mae: round4(base.mae),
    baseline_rmse: round4(base.rmse),
    baseline_r2: round4(base.r2),
  };
}

/** Three held-out schemes, each scoring the Huber curve and the median baseline. */
function valueCv(live: LivePoint[]): ValueModel['cv'] {
  const score = (train: LivePoint[], test: LivePoint[]): { v3: number[]; base: number[] } => {
    const huber = fitHuber(train, VALUE_OFFSET_TAU);
    const baseline = fitMedianBaseline(train);
    return {
      v3: test.map((t) => huberPredictLog(huber, t.logtvl, t.cat)),
      base: test.map((t) => baselinePredictLog(baseline, t.cat)),
    };
  };
  // Repeated 5-fold CV stratified by log-ratio quartile (5 repeats).
  const order = [...live].sort((x, y) => x.lr - y.lr);
  const stratum = new Map(order.map((t, r) => [t.p.slug, Math.min(3, Math.floor((4 * r) / order.length))]));
  const fiveFold = { v3: [] as { mae: number; rmse: number; r2: number }[], base: [] as { mae: number; rmse: number; r2: number }[] };
  for (let rep = 0; rep < 5; rep++) {
    const rng = mulberry32(2000 + rep);
    const folds: LivePoint[][] = [[], [], [], [], []];
    for (let s = 0; s < 4; s++) {
      const lst = live.filter((t) => stratum.get(t.p.slug) === s);
      for (let i = lst.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [lst[i], lst[j]] = [lst[j]!, lst[i]!];
      }
      lst.forEach((t, j) => folds[j % 5]!.push(t));
    }
    const v3Pred = new Map<string, number>();
    const basePred = new Map<string, number>();
    for (let f = 0; f < 5; f++) {
      const train = folds.filter((_, g) => g !== f).flat();
      const { v3, base } = score(train, folds[f]!);
      folds[f]!.forEach((t, i) => {
        v3Pred.set(t.p.slug, v3[i]!);
        basePred.set(t.p.slug, base[i]!);
      });
    }
    const actual = live.map((t) => t.lr);
    fiveFold.v3.push(valueMetrics(live.map((t) => v3Pred.get(t.p.slug)!), actual));
    fiveFold.base.push(valueMetrics(live.map((t) => basePred.get(t.p.slug)!), actual));
  }
  const meanOf = (xs: { mae: number; rmse: number; r2: number }[]): { mae: number; rmse: number; r2: number } => ({
    mae: xs.reduce((s, x) => s + x.mae, 0) / xs.length,
    rmse: xs.reduce((s, x) => s + x.rmse, 0) / xs.length,
    r2: xs.reduce((s, x) => s + x.r2, 0) / xs.length,
  });
  // Leave-one-category-out.
  const cats = [...new Set(live.map((t) => t.cat))].sort();
  const locoV3 = new Map<string, number>();
  const locoBase = new Map<string, number>();
  for (const c of cats) {
    const test = live.filter((t) => t.cat === c);
    const train = live.filter((t) => t.cat !== c);
    if (train.length < 20) continue;
    const { v3, base } = score(train, test);
    test.forEach((t, i) => {
      locoV3.set(t.p.slug, v3[i]!);
      locoBase.set(t.p.slug, base[i]!);
    });
  }
  const locoIdx = live.filter((t) => locoV3.has(t.p.slug));
  // Age splits both directions.
  const known = live.filter((t) => t.age !== null);
  const medAge = median(known.map((t) => t.age!));
  const oldTrain = known.filter((t) => t.age! >= medAge);
  const youngTrain = known.filter((t) => t.age! < medAge);
  const o2y = score(oldTrain, youngTrain);
  const y2o = score(youngTrain, oldTrain);
  return {
    five_fold: schemeFrom(meanOf(fiveFold.v3), meanOf(fiveFold.base)),
    leave_one_category_out: schemeFrom(
      valueMetrics(locoIdx.map((t) => locoV3.get(t.p.slug)!), locoIdx.map((t) => t.lr)),
      valueMetrics(locoIdx.map((t) => locoBase.get(t.p.slug)!), locoIdx.map((t) => t.lr)),
    ),
    age_old_to_young: schemeFrom(
      valueMetrics(o2y.v3, youngTrain.map((t) => t.lr)),
      valueMetrics(o2y.base, youngTrain.map((t) => t.lr)),
    ),
    age_young_to_old: schemeFrom(
      valueMetrics(y2o.v3, oldTrain.map((t) => t.lr)),
      valueMetrics(y2o.base, oldTrain.map((t) => t.lr)),
    ),
  };
}

/** Fit the Huber size curve on all live-token protocols and validate it. */
export function fitValueModel(snapshot: Snapshot): ValueModel {
  const live = livePoints(snapshot);
  const fit = fitHuber(live, VALUE_OFFSET_TAU);
  const counts = new Map<string, number>();
  for (const t of live) counts.set(t.cat, (counts.get(t.cat) ?? 0) + 1);
  const offsets: CategoryOffset[] = [...counts.entries()]
    .map(([category, live_count]) => {
      const offset = fit.offsets.get(category) ?? 0;
      return { category, live_count, offset: round4(offset), factor: round4(Math.exp(offset)) };
    })
    .sort((x, y) => y.live_count - x.live_count || (x.category < y.category ? -1 : 1));
  return {
    a: round4(fit.a),
    b: round4(fit.b),
    median_log10_tvl: round4(fit.medianLogTvl),
    exponent: round4(1 + fit.b / Math.LN10),
    live_count: live.length,
    global_median_ratio: round4(Math.exp(median(live.map((t) => t.lr)))),
    offsets,
    live_points: live
      .map((t) => ({ x: round4(t.logtvl), y: round4(t.lr) }))
      .sort((x, y) => x.x - y.x),
    cv: valueCv(live),
  };
}

/** Size-curve multiple for one protocol, decomposed for display. */
export function sizeCurveMultiple(
  vm: ValueModel,
  p: SnapshotProtocol,
): { multiple: number; base_factor: number; size_factor: number; category_factor: number; category_live_count: number } {
  const logtvl = Math.log10(Math.max(1, p.tvl_usd));
  const cat = vm.offsets.find((o) => o.category === (p.category ?? 'Uncategorized'));
  const offset = cat?.offset ?? 0;
  const logMultiple = vm.a + vm.b * (logtvl - vm.median_log10_tvl) + offset;
  return {
    multiple: round4(Math.min(MULTIPLE_MAX, Math.max(MULTIPLE_MIN, Math.exp(logMultiple)))),
    base_factor: round4(Math.exp(vm.a)),
    size_factor: round4(Math.exp(vm.b * (logtvl - vm.median_log10_tvl))),
    category_factor: round4(Math.exp(offset)),
    category_live_count: cat?.live_count ?? 0,
  };
}

/** Peer statistics the odds features read; shipped so the page recomputes. */
export interface PeerContext {
  median_age_days: number;
  global_token_rate: number;
  top_chains: string[];
  categories: Record<
    string,
    { n: number; k: number; logtvl: number[]; logage: number[]; mom: number[]; logch: number[] }
  >;
  global: { logtvl: number[]; logage: number[]; mom: number[]; logch: number[] };
}

export interface OddsModel {
  weights: number[];
  bias: number;
  feature_mean: number[];
  feature_sd: number[];
  platt_a: number;
  platt_b: number;
  lambda: number;
  peer: PeerContext;
  held_out_auc: number;
  held_out_brier: number;
  /** The previous six-feature model on the same folds, for the validation panel. */
  baseline_auc: number;
  baseline_brier: number;
  train_count: number;
  positive_count: number;
  calibration_quintiles: { predicted: number; observed: number; count: number }[];
}

function slugFold(slug: string): number {
  let h = 0;
  for (let i = 0; i < slug.length; i++) h = (h * 31 + slug.charCodeAt(i)) % 1_000_003;
  return h % 5;
}

const round6 = (n: number): number => Math.round(n * 1e6) / 1e6;

interface RowFacts {
  logtvl: number;
  mom: number;
  logage: number | null;
  logch: number;
  cat: string;
  y: number;
}

function rowFacts(p: SnapshotProtocol, asOf: string): RowFacts {
  const age = ageDays(asOf, p.listed_at);
  return {
    logtvl: Math.log10(Math.max(1, p.tvl_usd)),
    mom: Math.tanh((p.change_7d ?? 0) / MOMENTUM_SCALE),
    logage: age === null ? null : Math.log1p(age),
    logch: Math.log(Math.max(1, p.chains.length)),
    cat: p.category ?? 'Uncategorized',
    y: recordsNoToken(p) ? 0 : 1,
  };
}

/**
 * Build the peer context over a protocol set. Arrays are rounded to 6
 * decimals and sorted; feature computation reads these rounded arrays in
 * training, scoring and the dashboard alike, so every recomputation matches.
 */
function buildPeerContext(protocols: SnapshotProtocol[], asOf: string): PeerContext {
  const facts = protocols.map((p) => rowFacts(p, asOf));
  const ages = protocols.map((p) => ageDays(asOf, p.listed_at)).filter((a): a is number => a !== null);
  const categories: PeerContext['categories'] = {};
  const global = { logtvl: [] as number[], logage: [] as number[], mom: [] as number[], logch: [] as number[] };
  facts.forEach((f) => {
    const c = (categories[f.cat] ??= { n: 0, k: 0, logtvl: [], logage: [], mom: [], logch: [] });
    c.n++;
    c.k += f.y;
    c.logtvl.push(round6(f.logtvl));
    c.mom.push(round6(f.mom));
    c.logch.push(round6(f.logch));
    global.logtvl.push(round6(f.logtvl));
    global.mom.push(round6(f.mom));
    global.logch.push(round6(f.logch));
    if (f.logage !== null) {
      c.logage.push(round6(f.logage));
      global.logage.push(round6(f.logage));
    }
  });
  for (const c of Object.values(categories)) for (const key of ['logtvl', 'logage', 'mom', 'logch'] as const) c[key].sort((a, b) => a - b);
  for (const key of ['logtvl', 'logage', 'mom', 'logch'] as const) global[key].sort((a, b) => a - b);
  const chainCounts = new Map<string, { count: number; first: number }>();
  protocols.forEach((p) =>
    p.chains.forEach((ch) => {
      const e = chainCounts.get(ch);
      if (e) e.count++;
      else chainCounts.set(ch, { count: 1, first: chainCounts.size });
    }),
  );
  const topChains = [...chainCounts.entries()]
    .sort((a, b) => b[1].count - a[1].count || a[1].first - b[1].first)
    .slice(0, 8)
    .map(([ch]) => ch);
  return {
    median_age_days: ages.length ? median(ages) : UNKNOWN_AGE_DAYS,
    global_token_rate: round6(facts.reduce((s, f) => s + f.y, 0) / Math.max(1, facts.length)),
    top_chains: topChains,
    categories,
    global,
  };
}

function bisectLeft(sorted: number[], v: number): number {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid]! < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function bisectRight(sorted: number[], v: number): number {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid]! <= v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Mid-rank percentile of v among peers, optionally excluding one self occurrence. */
function peerPercentile(sorted: number[], v: number, excludeSelf: boolean): number {
  let n = sorted.length - (excludeSelf ? 1 : 0);
  if (n <= 0) return 0.5;
  let lo = bisectLeft(sorted, v);
  let hi = bisectRight(sorted, v);
  if (excludeSelf) {
    if (hi > lo) hi -= 1;
    else {
      lo = Math.max(0, lo - 1);
      hi = lo;
    }
  }
  return (lo + 0.5 * (hi - lo)) / n;
}

/** Median of the peer list with one occurrence of v removed. */
function medianExcluding(sorted: number[], v: number): number {
  const vals = [...sorted];
  const i = bisectLeft(vals, v);
  if (i < vals.length && vals[i] === v) vals.splice(i, 1);
  return vals.length ? median(vals) : v;
}

/**
 * The 28 odds features for one protocol. `isTrain` marks rows inside the
 * context's own set: their peer statistics exclude themselves
 * (leave-one-out), so a row never sees its own label.
 */
function oddsFeatures(p: SnapshotProtocol, asOf: string, ctx: PeerContext, isTrain: boolean): number[] {
  const f = rowFacts(p, asOf);
  const logtvl = round6(f.logtvl);
  const mom = round6(f.mom);
  const logch = round6(f.logch);
  const ageMissing = f.logage === null;
  const logage = round6(ageMissing ? Math.log1p(ctx.median_age_days) : f.logage!);
  const c = ctx.categories[f.cat];
  let rate: number;
  let cn: number;
  if (!c) {
    rate = ctx.global_token_rate;
    cn = 0;
  } else if (isTrain) {
    rate = (c.k - f.y + ODDS_RATE_PSEUDO_COUNT * ctx.global_token_rate) / (c.n - 1 + ODDS_RATE_PSEUDO_COUNT);
    cn = c.n - 1;
  } else {
    rate = (c.k + ODDS_RATE_PSEUDO_COUNT * ctx.global_token_rate) / (c.n + ODDS_RATE_PSEUDO_COUNT);
    cn = c.n;
  }
  const pct = (key: 'logtvl' | 'logage' | 'mom' | 'logch', v: number): number => {
    if (c && c.n - (isTrain ? 1 : 0) >= 4 && !(key === 'logage' && ageMissing)) return peerPercentile(c[key], v, isTrain);
    if (key === 'logage' && ageMissing) return 0.5;
    return peerPercentile(ctx.global[key], v, isTrain);
  };
  const meddiff = (key: 'logtvl' | 'logage' | 'mom' | 'logch', v: number): number => {
    if (c && c[key].length) return v - (isTrain ? medianExcluding(c[key], v) : median(c[key]));
    return v - median(ctx.global[key]);
  };
  const peer = [
    pct('logtvl', logtvl),
    pct('logage', logage),
    pct('mom', mom),
    pct('logch', logch),
    Math.log1p(Math.max(0, cn)),
    meddiff('logtvl', logtvl),
    meddiff('mom', mom),
    meddiff('logage', logage),
  ];
  const chainFlags = ctx.top_chains.map((ch) => (p.chains.includes(ch) ? 1 : 0));
  const nameFlags = [
    VERSIONED.test(p.name) ? 1 : 0,
    WRAPPED_WORD.test(p.name) ? 1 : 0,
    EXCHANGE_PREFIXES.some((x) => p.name.startsWith(x)) ? 1 : 0,
    p.category !== null && EXCLUDED_CATEGORIES.has(p.category) ? 1 : 0,
  ];
  return [
    logtvl,
    mom,
    logage,
    ageMissing ? 1 : 0,
    logch,
    rate,
    ...peer,
    ...chainFlags,
    p.chains.length >= 3 ? 1 : 0,
    p.chains.length >= 8 ? 1 : 0,
    ...nameFlags,
  ];
}

/** The previous six-feature set (include-self shrunk rate), kept as the CV baseline. */
function baselineFeatures(p: SnapshotProtocol, asOf: string, ctx: PeerContext): number[] {
  const f = rowFacts(p, asOf);
  const c = ctx.categories[f.cat];
  const rate = c ? (c.k + ODDS_RATE_PSEUDO_COUNT * ctx.global_token_rate) / (c.n + ODDS_RATE_PSEUDO_COUNT) : ctx.global_token_rate;
  return [
    Math.log10(Math.max(1, p.tvl_usd)),
    Math.tanh((p.change_7d ?? 0) / MOMENTUM_SCALE),
    Math.log1p(ageDays(asOf, p.listed_at) ?? ctx.median_age_days),
    ageDays(asOf, p.listed_at) === null ? 1 : 0,
    Math.log(Math.max(1, p.chains.length)),
    rate,
  ];
}

const sigmoid = (x: number): number => (x < -35 ? 0 : x > 35 ? 1 : 1 / (1 + Math.exp(-x)));

/**
 * Ridge logistic regression by Newton's method on standardized features,
 * with backtracking line search. Deterministic; the intercept is
 * unpenalized, the weights carry the ridge penalty.
 */
function trainLogisticNewton(
  X: number[][],
  y: number[],
  lambda: number,
): { weights: number[]; bias: number; mean: number[]; sd: number[] } {
  const n = X.length;
  const m = X[0]!.length;
  const mean = Array.from({ length: m }, (_, j) => X.reduce((s, x) => s + x[j]!, 0) / n);
  const sd = Array.from({ length: m }, (_, j) => {
    const v = Math.sqrt(X.reduce((s, x) => s + (x[j]! - mean[j]!) ** 2, 0) / n);
    return v > 0 ? v : 1;
  });
  const Z = X.map((x) => x.map((v, j) => (v - mean[j]!) / sd[j]!));
  const ybar = y.reduce((s, v) => s + v, 0) / n;
  let w = new Array(m).fill(0);
  let b = Math.log(ybar / (1 - ybar));
  const loss = (ww: number[], bb: number): number => {
    let s = 0.5 * lambda * ww.reduce((acc, v) => acc + v * v, 0);
    for (let i = 0; i < n; i++) {
      const z = bb + ww.reduce((acc, v, j) => acc + v * Z[i]![j]!, 0);
      const p = Math.min(0.999999, Math.max(1e-9, sigmoid(z)));
      s += -(y[i]! * Math.log(p) + (1 - y[i]!) * Math.log(1 - p));
    }
    return s;
  };
  let cur = loss(w, b);
  for (let iter = 0; iter < ODDS_NEWTON_ITERATIONS; iter++) {
    const g = w.map((v) => lambda * v);
    let gb = 0;
    const H = Array.from({ length: m }, () => new Array(m).fill(0));
    const hb = new Array(m).fill(0);
    let hbb = 0;
    for (let i = 0; i < n; i++) {
      const z = b + w.reduce((acc, v, j) => acc + v * Z[i]![j]!, 0);
      const p = sigmoid(z);
      const e = p - y[i]!;
      const q = p * (1 - p);
      gb += e;
      hbb += q;
      for (let j = 0; j < m; j++) {
        g[j]! += e * Z[i]![j]!;
        hb[j]! += q * Z[i]![j]!;
        for (let k = j; k < m; k++) H[j]![k]! += q * Z[i]![j]! * Z[i]![k]!;
      }
    }
    for (let j = 0; j < m; j++) {
      for (let k = 0; k < j; k++) H[j]![k] = H[k]![j]!;
      H[j]![j]! += lambda;
    }
    const A = [...H.map((row, j) => [...row, hb[j]!]), [...hb, hbb]];
    const step = solveLinear(A, [...g, gb]);
    let t = 1;
    let nw = w;
    let nb = b;
    let nl = cur;
    while (t > 1e-4) {
      nw = w.map((v, j) => v - t * step[j]!);
      nb = b - t * step[m]!;
      nl = loss(nw, nb);
      if (nl <= cur) break;
      t *= 0.5;
    }
    w = nw;
    b = nb;
    cur = nl;
    if (t * Math.max(...step.map((s) => Math.abs(s))) < 1e-7) break;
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
    const lo = bisectLeft(neg, x);
    const hi = bisectRight(neg, x);
    wins += lo + 0.5 * (hi - lo);
  }
  return wins / (pos.length * neg.length);
}

function brierOf(pairs: { score: number; label: number }[]): number {
  return pairs.reduce((s, p) => s + (p.score - p.label) ** 2, 0) / pairs.length;
}

/**
 * Train the launch-odds model on the snapshot's own labels with 5-fold
 * cross-validation and Platt recalibration. Deterministic: fixed folds,
 * fixed iterations, no randomness. The six-feature baseline is scored on
 * the same folds so the validation panel compares like with like.
 */
export function trainOdds(snapshot: Snapshot): OddsModel {
  const all = snapshot.protocols;
  const label = (p: SnapshotProtocol): number => (recordsNoToken(p) ? 0 : 1);
  const heldOut: { score: number; label: number }[] = [];
  const heldOutBase: { score: number; label: number }[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const train = all.filter((p) => slugFold(p.slug) !== fold);
    const test = all.filter((p) => slugFold(p.slug) === fold);
    const ctx = buildPeerContext(train, snapshot.as_of);
    const model = trainLogisticNewton(
      train.map((p) => oddsFeatures(p, snapshot.as_of, ctx, true)),
      train.map(label),
      ODDS_LAMBDA,
    );
    const baseModel = trainLogisticNewton(
      train.map((p) => baselineFeatures(p, snapshot.as_of, ctx)),
      train.map(label),
      ODDS_LAMBDA,
    );
    for (const p of test) {
      heldOut.push({ score: logisticPredict(model, oddsFeatures(p, snapshot.as_of, ctx, false)), label: label(p) });
      heldOutBase.push({ score: logisticPredict(baseModel, baselineFeatures(p, snapshot.as_of, ctx)), label: label(p) });
    }
  }
  const auc = aucOf(heldOut);
  // Platt recalibration on the pooled held-out predictions: p' = sigmoid(a*logit(p)+b).
  const logits = heldOut.map((h) => {
    const c = Math.min(0.999, Math.max(0.001, h.score));
    return Math.log(c / (1 - c));
  });
  const platt = trainLogisticNewton(
    logits.map((l) => [l]),
    heldOut.map((h) => h.label),
    0,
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
  const fullCtx = buildPeerContext(all, snapshot.as_of);
  const final = trainLogisticNewton(
    all.map((p) => oddsFeatures(p, snapshot.as_of, fullCtx, true)),
    all.map(label),
    ODDS_LAMBDA,
  );
  return {
    weights: final.weights.map(round6),
    bias: round6(final.bias),
    feature_mean: final.mean.map(round6),
    feature_sd: final.sd.map(round6),
    platt_a: round6(plattA),
    platt_b: round6(plattB),
    lambda: ODDS_LAMBDA,
    peer: fullCtx,
    held_out_auc: round4(auc),
    held_out_brier: round4(brierOf(recalibrated)),
    baseline_auc: round4(aucOf(heldOutBase)),
    baseline_brier: round4(brierOf(heldOutBase)),
    train_count: all.length,
    positive_count: all.filter((p) => label(p) === 1).length,
    calibration_quintiles: quintiles,
  };
}

/**
 * Launch odds for one protocol under a trained model (Platt-recalibrated).
 * Board rows are snapshot members, so their peer statistics exclude
 * themselves, exactly as in training.
 */
export function launchOdds(p: SnapshotProtocol, asOf: string, odds: OddsModel): number {
  const x = oddsFeatures(p, asOf, odds.peer, true);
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
  /** Size-curve multiple: base x size x category, clamped to [0.04, 1.00]. */
  multiple: number;
  base_factor: number;
  size_factor: number;
  category_factor: number;
  category_live_count: number;
  momentum_multiplier: number;
  age_days: number | null;
  implied_value_usd: number;
}

export function valueBreakdown(p: SnapshotProtocol, asOf: string, vm: ValueModel): ValueBreakdown {
  const sc = sizeCurveMultiple(vm, p);
  const momentum = p.change_7d === null ? 1 : 1 + MOMENTUM_WEIGHT * Math.tanh(p.change_7d / MOMENTUM_SCALE);
  const implied = Math.max(1, Math.round(p.tvl_usd * sc.multiple * momentum));
  return {
    multiple: sc.multiple,
    base_factor: sc.base_factor,
    size_factor: sc.size_factor,
    category_factor: sc.category_factor,
    category_live_count: sc.category_live_count,
    momentum_multiplier: round4(momentum),
    age_days: ageDays(asOf, p.listed_at),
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
  value_model: ValueModel;
  odds_model: OddsModel & { features: string[] };
  rows: BoardRow[];
  live: LiveRow[];
  held_out: HeldOutRow[];
}

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const vm = fitValueModel(snapshot);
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
    const bd = valueBreakdown(p, snapshot.as_of, vm);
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
    value_model: vm,
    odds_model: { ...odds, features: oddsFeatureNames(odds.peer.top_chains) },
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
