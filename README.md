# Undervisited Radar — Rank the Next Roblox Breakout

A forecaster for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given one snapshot of Roblox game records, it ranks the eligible games
(under 25,000 visits) most likely to pass 100,000 visits within the next
30 days.

## Run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # explicit paths (local testing)
```

Python 3.13, standard library only, no network, deterministic, ~50 ms
per snapshot (cap: 2 s).

## Method

A breakout needs roughly `(100,000 − visits) / 30` new visits a day,
sustained — so the signal is *sustained, smooth* growth, not a high
recent level and not a one-day spike. For each eligible game:

- a log-linear fit of log(daily visits) over its live days gives a
  per-day growth slope; the fit residual measures smoothness (a spike
  that fades leaves a huge residual, a steady climber a small one);
- short histories are shrunk hard — with only two live days a perfect
  fit means nothing, so the slope is pulled toward zero and the
  residual toward a pessimistic value;
- the recent level (mean of the last 3 days) against the daily rate the
  game still needs, the favorites share and session length (staying
  power), and the game's age (no breakout in the practice data was
  60+ days old).

Those features feed a small logistic model fitted on the 12 public
practice snapshots (2,325 eligible games, 68 breakouts). Games are
ranked by the fitted breakout probability.

The week type is read from the population — the median per-game growth
slope and median week-over-week ratio across eligible games — and sets
the pick count, because the score punishes extra picks past the number
of breakouts: no-breakout week → empty list, quiet week → top 3,
normal week → top 8, viral week → top 10.

## Dev results (kit checker, 13 public examples)

| case | score | bar | | case | score | bar |
|------|-------|-----|-|------|-------|-----|
| ex1  | 1.000 | 1.0 | pass | p07 | 0.722 | 0.4 | pass |
| p01  | 0.235 | 0.4 | — | p08 | 0.870 | 0.4 | pass |
| p02  | 0.000 | 0.4 | — | p09 | 0.699 | 0.4 | pass |
| p03  | 0.765 | 0.4 | pass | p10 | 1.000 | 0.4 | pass |
| p04  | 0.459 | 0.4 | pass | p11 | 1.000 | 0.4 | pass |
| p05  | 0.413 | 0.4 | pass | p12 | 1.000 | 0.4 | pass |
| p06  | 0.422 | 0.4 | pass | | | | |

11 of 13 pass. The two misses are quiet weeks (2–3 breakouts) where the
true breakouts sit just below the top-3 cut; the no-breakout weeks are
all caught (empty list).

## License

MIT — see [LICENSE](LICENSE).
