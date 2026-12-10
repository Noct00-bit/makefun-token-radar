# makefun-token-radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/Noct00-bit/makefun-token-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/Noct00-bit/makefun-token-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

A token launch radar for make.fun's "Build the best token launch radar"
bounty. `main.ts` (Node 22, standard library only) reads the sealed
DefiLlama snapshot at `/input/snapshot.json`, ranks every protocol that
records no token by an implied launch value, and writes a static
dashboard with a farm plan for each protocol.

Two models measure themselves from the snapshot. The value model is
a Huber size curve: log(mcap/TVL) regressed on log10 TVL over the 128
live-token protocols, with category offsets shrunk at τ=12. Live-token
mcap/TVL falls with size (the fit puts token mcap at roughly
TVL^0.54), so the size-blind category median this board used before
systematically overvalued large protocols. The curve beats that
baseline on every held-out scheme shipped in the data: repeated
5-fold CV (log-multiple MAE 1.57 vs 1.76), leave-one-category-out
(1.60 vs 1.80), and age splits both directions. Gross implied value
= TVL × size-curve multiple × momentum (saturating 7-day tanh, kept
as a labeled timing assumption; age/chain multipliers were removed
after held-out tests showed no measured value effect).

The odds model: a ridge logistic regression (Newton, λ=10) over 28
features — base figures, the leave-one-out shrunk category token
rate, within-category peer percentiles and median deviations,
chain-identity flags, and structural name flags — trained on the
snapshot's own labels (416 record a token, 342 record none). Every
peer statistic is leave-one-out, in training and in scoring.
Validated with deterministic 5-fold cross-validation and Platt
recalibration: held-out AUC 0.789, Brier 0.187, against 0.752 for
the previous six-feature model on the same folds.

The board ranks by expected value = launch odds × gross implied, and
each row carries farm economics: gas and slippage cost, hands-on
hours, expected reward under stated assumptions (5% airdrop pool,
competing farm capital $250k + 1% of TVL), net dollars per hour with
2.5%/10% pool sensitivities, and a Farm / Farm small / Watch verdict.

All 758 snapshot protocols are accounted for in an explicit ledger:
416 record a token (set aside; 128 with a live market cap fit the
size curve), 342 record none — 144 screened out as wrapped, staked,
bridged, CEX, versioned or exchange products, 198 pre-token
candidates. Of those, 178 are ranked (40 watchlist + 138 early) and
20 above-floor protocols the house screen excluded via a parent
record the snapshot does not carry are listed held out, with
reasons.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input snapshot.json
```

Writes `out/board.json`, `out/data.js`, `out/dashboard/`,
`out/screenshots/` and `out/dossier.json`. Open
`out/dashboard/index.html` in a browser; it renders with no network.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
