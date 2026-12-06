#!/usr/bin/env python3
"""Undervisited Radar -- rank the next Roblox breakout.

Round-1 base algorithm:
  * candidates: games with visits < 25,000
  * main branch (nonzero days >= 5 and age > 4): Theil-Sen robust slope on
    ln(daily visits), robust intercept, level = 0.5*fit + 0.5*mean(last 3),
    retention multiplier on the growth rate, 30-day exponential projection
  * newborn branch: level * growth multiplier G, 30-day linear projection
  * score = ln(projected / 100,000)
  * week type from drift + mr (oldg / plat only cross-check the grey zone)
  * pick budget per week type, only games with score > 0 are emitted

Standard library only. No randomness, no network, no external files.
"""

import json
import math
import os
import sys
from statistics import median

# ---------------------------------------------------------------- constants
VISIT_CAP = 25000.0      # only games with visits < 25000 are eligible
HORIZON = 30             # days of projection
TARGET = 100000.0        # score = ln(projected / TARGET)

RET_FAV_W = 0.25         # retention multiplier: favorites weight
RET_FAV_REF = 0.05
RET_SESS_W = 0.125       # retention multiplier: session weight
RET_SESS_REF = 13.0
RET_SESS_SPAN = 7.0
RET_MIN = 0.6
RET_MAX = 1.4
GROWTH_MIN = -0.02       # clamp on the effective daily growth rate
GROWTH_MAX = 0.20

NB_BASE = 2.5            # newborn growth multiplier base
NB_FAV_REF = 0.07
NB_SESS_REF = 18.0
NB_FACTOR_CAP = 1.5
SESS_DEFAULT_MAIN = 13.0
SESS_DEFAULT_NEWBORN = 18.0

DRIFT_NONE = -0.018      # week classification thresholds
MR_NONE = 0.92
MR_VIRAL = 1.15
MR_NORMAL = 1.00
OLDG_STRONG = 0.92
PLAT_STRONG = 1.08
OLDG_EXTREME = 0.90
PLAT_EXTREME = 1.02
OLDG_MIN_SAMPLE = 20

PICKS_VIRAL = 10
PICKS_NORMAL = 5
PICKS_QUIET = 3
PICKS_GREY = 2

SPIKE_MIN = 3.0
SPIKE_PENALTY = 1.5
POST_SLOPE_MIN = -0.10    # post-peak log-decay slope that marks a faded spike
CLIMB_SESS_GATE = 18.0    # session-time gate of the newborn climb multiplier
FAV_PENALTY_AT = 0.15     # favorites ratio above which a game is penalised
FAV_PENALTY = 1.0
DAY1_SESS_MIN = 25.0     # method A day-1 quality bonus gate
DAY1_FAV_MIN = 0.05
DAY1_VISITS_MIN = 500.0
DAY1_BONUS = 1.1


# ------------------------------------------------------------------ helpers
def num(value):
    """Coerce a snapshot field to float; missing / malformed -> 0.0."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def session_of(game):
    """Average session minutes, or None when the field is absent."""
    raw = game.get("avg_session_min")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def daily_of(game):
    """Daily visits as a list of floats, oldest first."""
    raw = game.get("daily_visits") or []
    return [num(x) for x in raw]


def theil_sen(d):
    """Theil-Sen slope/intercept of ln(d) over the nonzero days.

    Returns (s, b) with b the median of ln(d[i]) - s*i, or None when fewer
    than two nonzero days exist.
    """
    idx = [i for i, x in enumerate(d) if x > 0]
    if len(idx) < 2:
        return None
    logs = dict((i, math.log(d[i])) for i in idx)
    slopes = []
    for a in range(len(idx)):
        i = idx[a]
        li = logs[i]
        for c in range(a + 1, len(idx)):
            j = idx[c]
            slopes.append((logs[j] - li) / (j - i))
    if not slopes:
        return None
    s = median(slopes)
    b = median([logs[i] - s * i for i in idx])
    return s, b


def ols_slope(points):
    """Plain least-squares slope of (x, y) pairs; None when underdetermined."""
    m = len(points)
    if m < 2:
        return None
    mx = sum(p[0] for p in points) / m
    my = sum(p[1] for p in points) / m
    cov = sum((p[0] - mx) * (p[1] - my) for p in points)
    var = sum((p[0] - mx) ** 2 for p in points)
    if var == 0:
        return None
    return cov / var


def mean_of_last3(d):
    tail = d[-3:]
    if not tail:
        return 0.0
    return sum(tail) / len(tail)


# ------------------------------------------------------------------ scoring
def score_game(game):
    """Return (score, level) for one game."""
    d = daily_of(game)
    n = len(d)
    visits = num(game.get("visits"))
    favorites = num(game.get("favorites"))
    fav = favorites / visits if visits > 0 else 0.0
    age = num(game.get("days_since_release"))
    sess = session_of(game)
    nonzero = [i for i, x in enumerate(d) if x > 0]

    if len(nonzero) >= 5 and age > 4:
        # ---------------------------------------------------- main branch
        ts = theil_sen(d)
        if ts is None:
            s = 0.0
            b = math.log(d[nonzero[0]])
        else:
            s, b = ts
        fit = math.exp(b + (n - 1) * s)
        level = 0.5 * fit + 0.5 * mean_of_last3(d)
        sess_main = SESS_DEFAULT_MAIN if sess is None else sess
        ret = 1.0 + RET_FAV_W * (fav - RET_FAV_REF) / RET_FAV_REF \
            + RET_SESS_W * (sess_main - RET_SESS_REF) / RET_SESS_SPAN
        ret = min(max(ret, RET_MIN), RET_MAX)
        growth = min(max(s * ret, GROWTH_MIN), GROWTH_MAX)
        projected = visits
        step = level
        base = 1.0 + growth
        for _ in range(HORIZON):
            step *= base
            projected += step
        score = math.log(projected / TARGET) if projected > 0 else -1000.0

        # explicit spike penalty: a spike that keeps fading after its peak
        # (main branch only, age >= 5, peak at least 3 days before the end)
        if age >= 5 and n >= 2:
            mx = max(d)
            imx = d.index(mx)
            other = (sum(d) - mx) / (n - 1)
            spike = mx / (other + 10.0)
            if imx <= n - 3 and spike >= SPIKE_MIN:
                pts = []
                for k in range(n - imx - 1):
                    val = d[imx + 1 + k]
                    if val > 0:
                        pts.append((float(k), math.log(val)))
                ps = ols_slope(pts)
                if ps is not None and ps <= POST_SLOPE_MIN:
                    score -= SPIKE_PENALTY
        # change 4: very high favorites ratio is a negative signal
        if fav >= FAV_PENALTY_AT:
            score -= FAV_PENALTY
        return score, level

    # ------------------------------------------------------- newborn branch
    if age <= 1 and n > 0:
        level2 = d[-1]
    else:
        level2 = mean_of_last3(d)
    sess_nb = SESS_DEFAULT_NEWBORN if sess is None else sess
    fav_factor = min(fav / NB_FAV_REF, NB_FACTOR_CAP)
    sess_factor = min(sess_nb / NB_SESS_REF, NB_FACTOR_CAP)
    # change 2: the newborn favorites factor is squared (cap stays 1.5 -> 2.25)
    growth_mult = NB_BASE * (0.7 + 0.6 * fav_factor * fav_factor) \
        * (0.8 + 0.4 * sess_factor)
    # change 3: gated climb multiplier (only rewards a rising trajectory;
    # a missing session time counts as 18.0 and therefore passes the gate)
    if len(nonzero) >= 2 and sess_nb >= CLIMB_SESS_GATE:
        ramp = d[nonzero[-1]] / d[nonzero[0]]
        if ramp > 1.0:
            growth_mult *= ramp * ramp
    projected = visits + HORIZON * level2 * growth_mult
    score = math.log(projected / TARGET) if projected > 0 else -1000.0
    # method A: day-1 quality bonus -- a day-1 game with a big first day, a very
    # long session and a healthy favorites ratio is an early breakout signal
    if age <= 1 and sess_nb >= DAY1_SESS_MIN and fav >= DAY1_FAV_MIN \
            and n > 0 and d[-1] >= DAY1_VISITS_MIN:
        score += DAY1_BONUS
    # change 4: very high favorites ratio is a negative signal
    if fav >= FAV_PENALTY_AT:
        score -= FAV_PENALTY
    return score, level2


# ---------------------------------------------------------- week classifier
def halves(d):
    """Split the daily series at n//2 -> (first_half_sum, second_half_sum)."""
    h = len(d) // 2
    return sum(d[:h]), sum(d[h:])


def week_metrics(games):
    """drift / mr (main classifier) plus oldg / plat (grey-zone cross-checks)."""
    slopes = []
    ratios = []
    old_ratios = []
    all_ratios = []
    first_total = 0.0
    second_total = 0.0
    for g in games:
        d = daily_of(g)
        if not d:
            continue
        visits = num(g.get("visits"))
        age = num(g.get("days_since_release"))
        ts = theil_sen(d)
        if ts is not None and visits >= VISIT_CAP:
            slopes.append(ts[0])
        first, second = halves(d)
        first_total += first
        second_total += second
        if first > 20:
            ratios.append(second / first)
        smoothed = (second + 20.0) / (first + 20.0)
        all_ratios.append(smoothed)
        if age >= 90:
            old_ratios.append(smoothed)
    drift = median(slopes) if slopes else 0.0
    mr = median(ratios) if ratios else 1.0
    if len(old_ratios) >= OLDG_MIN_SAMPLE:
        oldg = median(old_ratios)
    elif all_ratios:
        oldg = median(all_ratios)
    else:
        oldg = 1.0
    plat = second_total / first_total if first_total > 0 else 1.0
    return drift, mr, oldg, plat


def pick_budget(drift, mr, oldg, plat):
    """Week type -> pick budget (0 means empty list)."""
    low_drift = drift <= DRIFT_NONE
    low_mr = mr < MR_NONE
    if low_drift and low_mr:
        if oldg >= OLDG_STRONG and plat >= PLAT_STRONG:
            return PICKS_GREY
        return 0
    if low_drift != low_mr:
        if oldg < OLDG_EXTREME or plat < PLAT_EXTREME:
            return 0
        return PICKS_GREY
    if mr >= MR_VIRAL:
        return PICKS_VIRAL
    if mr >= MR_NORMAL:
        return PICKS_NORMAL
    return PICKS_QUIET


def rank(games):
    """Return the ranked list of ids for one snapshot."""
    budget = pick_budget(*week_metrics(games))
    if budget <= 0:
        return []
    scored = []
    seen = set()
    for g in games:
        if num(g.get("visits")) >= VISIT_CAP:
            continue
        gid = str(g.get("id"))
        if gid in seen:
            continue
        seen.add(gid)
        score, level = score_game(g)
        scored.append((score, level, gid))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return [t[2] for t in scored[:budget] if t[0] > 0]


# ---------------------------------------------------------------------- io
def process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    games = data.get("games", []) if isinstance(data, dict) else data
    ranked = rank(games)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        process(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            process(os.path.join(in_dir, name),
                    os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
