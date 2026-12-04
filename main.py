"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
likeliest first) to /output/<id>.out.  Python 3.13, standard library only,
no network, fully deterministic.

Method
------
A game breaks out when it is eligible (visits < 25,000) and its visits plus
its next-30-days visits reach 100,000, so it needs roughly
(100,000 - visits) / 30 new visits a day, sustained.  The snapshots are
simulated, and the signal that separates future breakouts from the rest is
*sustained, smooth* growth, not a high recent level and not a one-day spike:

* a log-linear fit of log(daily visits) over the days the game was live
  gives a per-day growth slope; the fit residual measures smoothness
  (a lone spike that fades leaves a huge residual, a steady climber a
  small one).  Short histories are shrunk hard: with only two live days a
  perfect fit means nothing, so the slope is pulled toward zero and the
  residual toward a pessimistic value.
* the recent level (mean of the last 3 days) against the daily rate the
  game still needs, the favorites share and the session length (staying
  power, noisily), and the age of the game (no breakout in the practice
  data was 60+ days old).

Those features feed a small logistic model whose coefficients were fitted
on the 12 public practice snapshots (2,325 eligible games, 68 breakouts).
Games are ranked by the fitted breakout probability.

Week type
---------
The kind of week is not in the snapshot but shows in the population: the
median per-game growth slope and the median week-over-week ratio across
eligible games are lowest in no-breakout weeks, higher in quiet weeks,
higher still in normal weeks, highest in viral weeks.  That sets the
pick count, because the score punishes extra picks past the number of
breakouts: no-breakout week -> empty list (any pick scores 0); quiet
week -> top 3; normal week -> top 8; viral week -> top 10 (there are
11-18 breakouts, so all ten slots are free).
"""

import json
import math
import os
import sys

# --- fitted logistic model (fit on the 12 public practice snapshots) ---
# Feature order: lrec slope resid fav sess ldays new lneed lspike recneed
#                mono accel gspan old60 sg
_BIAS = -4.2555
_W = [
    0.5688,   # lrec     log recent daily level
    0.2370,   # slope    log-linear daily growth (shrunk)
    -0.5563,  # resid    fit residual: smoothness (lower is better)
    0.2923,   # fav      favorites / visits
    0.2215,   # sess     avg session minutes, capped at 30, scaled
    -0.0349,  # ldays    log days since release
    0.1130,   # new      1 when at most 2 live days
    -0.1425,  # lneed    log daily rate still needed to reach 100k
    0.0319,   # lspike   log(max day / median day)
    0.1026,   # recneed  recent level / needed daily rate
    0.0182,   # mono     share of live days that rose vs the previous
    0.0077,   # accel    log(recent 3 days / previous 3 days)
    0.0183,   # gspan    log(last / first live day) per day (shrunk)
    -0.2315,  # old60    1 when 60+ days old
    0.6454,   # sg       slope * (1 - resid): smooth growth
]
_MU = [
    4.7122, 0.0145, 0.2512, 0.0525, 0.4573, 3.5728, 0.0563, 8.0458,
    1.5899, 0.0999, 0.4669, 0.2083, 0.0128, 0.3751, 0.0063,
]
_SD = [
    1.5461, 0.0595, 0.1563, 0.0298, 0.2417, 1.5817, 0.2306, 0.0715,
    2.0997, 0.1673, 0.1813, 0.6339, 0.0601, 0.4841, 0.0410,
]

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
FORECAST_DAYS = 30


def _loglin(days, values):
    """Slope and residual std of log(values) regressed on days."""
    n = len(days)
    mx = sum(days) / n
    my = sum(values) / n
    den = sum((x - mx) ** 2 for x in days)
    if den == 0:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(days, values)) / den
    resid = math.sqrt(
        sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(days, values)) / n
    )
    return slope, resid


def _features(game):
    # Defensive reads: a single odd record must not crash the run.
    daily = game.get("daily_visits") or []
    n = len(daily)
    if n == 0:
        # No history at all: nothing to forecast from.
        return [0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0,
                math.log(max(1.0, (BREAKOUT_VISITS - game.get("visits", 0)) / 30.0)),
                0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]
    live = [(i, v) for i, v in enumerate(daily) if v > 0]
    na = len(live)
    if na >= 2:
        xs = [i for i, _ in live]
        ys = [math.log(v) for _, v in live]
        slope, resid = _loglin(xs, ys)
        mono = sum(1 for a, b in zip(live, live[1:]) if b[1] > a[1]) / max(1, na - 1)
        span = live[-1][0] - live[0][0]
        gspan = math.log(live[-1][1] / max(1, live[0][1])) / max(1, span)
    else:
        slope, resid, mono, gspan = 0.0, 0.0, 0.5, 0.0
    # Short histories say little: shrink the slope toward zero and the
    # residual toward a pessimistic value (a 2-point fit is exact by
    # construction and must not read as "perfectly smooth growth").
    slope = max(-0.1, min(0.35, slope)) * na / (na + 4.0)
    resid = (na * resid + 4.0 * 0.30) / (na + 4.0) if na >= 1 else 0.30
    gspan = max(-0.1, min(0.35, gspan)) * na / (na + 4.0)

    recent = sum(daily[-3:]) / 3.0
    prev3 = sum(daily[-6:-3]) / 3.0 if n >= 6 else recent
    accel = max(-1.0, min(1.5, math.log(max(1.0, recent) / max(1.0, prev3))))
    half = max(1, n // 2)
    first = sum(daily[:half]) / half
    second = sum(daily[half:]) / max(1, n - half)
    ratio = second / max(1.0, first)
    med = sorted(daily)[n // 2]
    spike = max(daily) / max(1.0, med)
    visits = game.get("visits", 0)
    need = (BREAKOUT_VISITS - visits) / float(FORECAST_DAYS)
    days = max(1, game.get("days_since_release", 1))
    return [
        math.log(recent + 1.0),
        slope,
        resid,
        game.get("favorites", 0) / max(1, visits),
        min(game.get("avg_session_min", 0.0), 30.0) / 30.0,
        math.log(days),
        1.0 if na <= 2 else 0.0,
        math.log(need),
        math.log(spike),
        recent / max(1.0, need),
        mono,
        accel,
        gspan,
        1.0 if days >= 60 else 0.0,
        slope * (1.0 - min(resid, 1.0)),
    ]


def _probability(feats):
    z = _BIAS
    for w, f, mu, sd in zip(_W, feats, _MU, _SD):
        z += w * (f - mu) / sd
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _week_type(eligible):
    """Classify the week from the eligible population's growth.

    Returns "none", "quiet", "normal" or "viral".
    """
    slopes = []
    ratios = []
    for game in eligible:
        daily = game.get("daily_visits") or []
        n = len(daily)
        live = [(i, v) for i, v in enumerate(daily) if v > 0]
        if len(live) >= 2:
            xs = [i for i, _ in live]
            ys = [math.log(v) for _, v in live]
            slope, _ = _loglin(xs, ys)
            slopes.append(slope)
        half = max(1, n // 2)
        first = sum(daily[:half]) / half
        second = sum(daily[half:]) / max(1, n - half)
        ratios.append(second / max(1.0, first))
    if not slopes or not ratios:
        return "normal"
    slopes.sort()
    ratios.sort()
    med_slope = slopes[len(slopes) // 2]
    med_ratio = ratios[len(ratios) // 2]
    if med_slope < -0.012 and med_ratio < 1.02:
        return "none"
    if med_slope >= 0.02 or med_ratio >= 1.40:
        return "viral"
    if med_slope >= 0.0 or med_ratio >= 1.10:
        return "normal"
    return "quiet"


_PICK_COUNT = {"none": 0, "quiet": 3, "normal": 8, "viral": 10}


def rank(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_MAX_VISITS]
    if not eligible:
        return []
    scored = []
    for game in eligible:
        scored.append((_probability(_features(game)), game["id"]))
    # Highest probability first; id breaks ties so the output is stable.
    scored.sort(key=lambda item: (-item[0], item[1]))
    kind = _week_type(eligible)
    return [gid for _, gid in scored[: _PICK_COUNT[kind]]]


def _find_case():
    """Return (input_path, output_path) for this run."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = "/input"
    out_dir = "/output"
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if names:
            name = names[0]
            return (
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"),
            )
    # Local fallback: snapshot on stdin, answer on stdout.
    return None, None


def main():
    in_path, out_path = _find_case()
    if in_path is None:
        snapshot = json.load(sys.stdin)
        sys.stdout.write(json.dumps({"ranked": rank(snapshot)}) + "\n")
        return
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    answer = json.dumps({"ranked": rank(snapshot)}) + "\n"
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(answer)


if __name__ == "__main__":
    main()
