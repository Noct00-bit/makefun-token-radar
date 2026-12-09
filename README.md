# makefun-token-radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/Noct00-bit/makefun-token-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/Noct00-bit/makefun-token-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

A token launch radar for make.fun's "Build the best token launch radar"
bounty. `main.ts` (Node 22, standard library only) reads the sealed
DefiLlama snapshot at `/input/snapshot.json`, ranks every protocol that
records no token by an implied launch value, and writes a static
dashboard with a farm plan for each protocol.

Two models measure themselves from the snapshot. The value model:
each category's multiple is the median market-cap/TVL ratio of that
category's live-token protocols, log-shrunk toward the global median;
gross implied value = TVL × category multiple × momentum (saturating
7-day tanh) × tokenless age × chain breadth. The odds model: a
logistic regression over six snapshot features (log TVL, momentum,
tokenless age with median imputation + missing flag, chain count,
shrunk category token rate), trained on the snapshot's own labels
(416 record a token, 342 record none), validated with deterministic
5-fold cross-validation (held-out AUC 0.75) and Platt recalibration.
The board ranks by expected value = launch odds × gross implied, and
each row carries farm economics: gas and slippage cost, hands-on
hours, expected reward under stated assumptions (5% airdrop pool,
competing farm capital $250k + 1% of TVL), net dollars per hour with
2.5%/10% pool sensitivities, and a Farm / Farm small / Watch verdict.

The board covers all 40 watchlist protocols plus every below-floor
protocol passing the visible house screen (178 rows); 20 above-floor
protocols the house screen excluded via a parent record the snapshot
does not carry are listed held out, with reasons.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input snapshot.json
```

Writes `out/board.json`, `out/data.js`, `out/dashboard/`,
`out/screenshots/` and `out/dossier.json`. Open
`out/dashboard/index.html` in a browser; it renders with no network.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
