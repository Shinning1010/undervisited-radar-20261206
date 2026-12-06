#!/usr/bin/env python3
"""Undervisited Radar: rank the games under 25,000 visits most likely to break out.

The method (round-2 final): Theil-Sen robust growth slope on log daily visits,
a retention multiplier on the growth rate, a 30-day exponential extrapolation
scored as ln(projected / 100000); games without enough history use a level x
growth-multiple branch instead. One explicit penalty for a spike that fades,
and one for an implausibly high favorites share. The number of picks comes from
the kind of week the snapshot shows.

Standard library only, no network, no randomness, no external files.
Reads /input/<id>.in and writes /output/<id>.out (MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR stand in for those on a host driver); `main.py <in> <out>`
runs one snapshot.
"""

import json
import math
import os
import sys

# --- Round-1 constants (do not tune) -----------------------------------------
VISIT_CAP = 25000.0          # only games with visits < 25,000 may be picked
SCORE_TARGET = 100000.0      # score = ln(projected / 100000)
HORIZON = 30                 # days of extrapolation
RET_FAV_W = 0.25             # ret: favorites weight
RET_FAV_BASE = 0.05          # ret: favorites reference
RET_SESS_W = 0.125           # ret: session weight
RET_SESS_BASE = 13.0         # ret: session reference (also the missing-session value)
RET_SESS_SPAN = 7.0
RET_LO = 0.6                 # ret clamp
RET_HI = 1.4
G_LO = -0.02                 # effective daily growth clamp
G_HI = 0.20
NEW_G = 2.5                  # newborn growth multiple
NEW_FAV_BASE = 0.07          # newborn favorites reference
NEW_SESS_BASE = 18.0         # newborn session reference (also the missing-session value)
NEW_CAP = 1.5                # cap of both newborn factors
MIN_NZ_MAIN = 5              # main branch: nonzero days needed
MIN_AGE_MAIN = 4             # main branch: age must exceed this
SPIKE_MIN = 3.0              # spike ratio that arms the penalty
SPIKE_PENALTY = 1.5          # faded-spike penalty
DRIFT_NONE = -0.018          # week type: drift at or below this ...
MR_NONE = 0.92               # ... and mr below this: no breakouts
MR_VIRAL = 1.15
MR_NORMAL = 1.00
OLDG_STRONG = 0.92           # grey-zone cross-check thresholds
PLAT_STRONG = 1.08
OLDG_LOW = 0.90
PLAT_LOW = 1.02
PICKS_VIRAL = 10
PICKS_NORMAL = 5
PICKS_QUIET = 3
PICKS_GREY = 2

# --- Round-2 constants (the four changes) -------------------------------------
POST_SLOPE_MAX = -0.10       # change 1: post-peak log-decay slope that marks a faded spike
FAV_PENALTY_T = 0.15         # change 4: favorites share at or above this ...
FAV_PENALTY = 1.0            # ... costs this much score
RAMP_SESS_GATE = 18.0        # change 3: the session gate (the round-1 newborn session base)


def median(values):
    """Median; the mean of the two middle values for an even count."""
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return None
    if n % 2 == 1:
        return vals[n // 2]
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def theil_sen(d):
    """(slope, intercept) of ln d over the nonzero days, by Theil-Sen."""
    nz = [i for i, x in enumerate(d) if x > 0]
    if len(nz) < 2:
        return None
    slopes = []
    for a in range(len(nz)):
        i = nz[a]
        li = math.log(d[i])
        for b in range(a + 1, len(nz)):
            j = nz[b]
            slopes.append((math.log(d[j]) - li) / (j - i))
    s = median(slopes)
    if s is None:
        return None
    intercepts = [math.log(d[i]) - s * i for i in nz]
    return s, median(intercepts)


def post_peak_slope(d, imx):
    """OLS slope of ln(d) against the day offset after the peak, /day.

    Only days after the peak with d > 0 take part; None when fewer than two
    points are left, so no slope can be estimated.
    """
    pts = []
    for k, idx in enumerate(range(imx + 1, len(d))):
        if d[idx] > 0:
            pts.append((float(k), math.log(d[idx])))
    if len(pts) < 2:
        return None
    n = float(len(pts))
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    num = sum((p[0] - mx) * (p[1] - my) for p in pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0.0:
        return None
    return num / den


class Game:
    __slots__ = ("id", "visits", "fav", "sess", "sess_missing", "age", "d",
                 "n", "nz", "first_nz", "last_nz", "half1", "half2")

    def __init__(self, raw):
        self.id = str(raw.get("id", ""))
        self.visits = float(raw.get("visits", 0) or 0)
        favorites = float(raw.get("favorites", 0) or 0)
        self.fav = favorites / self.visits if self.visits > 0 else 0.0
        sess = raw.get("avg_session_min", None)
        self.sess_missing = sess is None
        self.sess = 0.0 if self.sess_missing else float(sess)
        age = raw.get("days_since_release", None)
        self.age = 0 if age is None else int(age)
        d = [float(x) for x in (raw.get("daily_visits") or [])]
        self.d = d if d else [0.0]
        self.n = len(self.d)
        nz = [i for i, x in enumerate(self.d) if x > 0]
        self.nz = len(nz)
        self.first_nz = nz[0] if nz else 0
        self.last_nz = nz[-1] if nz else 0
        h = self.n // 2
        self.half1 = sum(self.d[:h])
        self.half2 = sum(self.d[h:])


def week_signals(games):
    """drift, mr (main classifiers) and oldg, plat (grey-zone cross-check)."""
    slopes = []
    for g in games:
        if g.visits >= VISIT_CAP:
            ts = theil_sen(g.d)
            if ts is not None:
                slopes.append(ts[0])
    drift = median(slopes)
    drift = 0.0 if drift is None else drift

    ratios = [g.half2 / g.half1 for g in games if g.half1 > 20.0]
    mr = median(ratios)
    mr = 1.0 if mr is None else mr

    old = [(g.half2 + 20.0) / (g.half1 + 20.0) for g in games if g.age >= 90]
    if len(old) < 20:
        old = [(g.half2 + 20.0) / (g.half1 + 20.0) for g in games]
    oldg = median(old)
    oldg = 1.0 if oldg is None else oldg

    tot1 = sum(g.half1 for g in games)
    tot2 = sum(g.half2 for g in games)
    plat = tot2 / tot1 if tot1 > 0 else 1.0
    return drift, mr, oldg, plat


def pick_budget(games):
    """How many picks this week allows; 0 means an empty list."""
    drift, mr, oldg, plat = week_signals(games)
    drift_low = drift <= DRIFT_NONE
    mr_low = mr < MR_NONE
    if drift_low and mr_low:
        # No-breakout week, unless both cross-check signals strongly disagree.
        if oldg >= OLDG_STRONG and plat >= PLAT_STRONG:
            return PICKS_GREY
        return 0
    if drift_low != mr_low:
        # Grey zone: one signal alone, empty only on an extreme cross-check.
        if oldg < OLDG_LOW or plat < PLAT_LOW:
            return 0
        return PICKS_GREY
    if mr >= MR_VIRAL:
        return PICKS_VIRAL
    if mr >= MR_NORMAL:
        return PICKS_NORMAL
    return PICKS_QUIET


def score_game(g):
    """(score, level) of one eligible game."""
    d = g.d
    n = g.n
    last3 = sum(d[-3:]) / float(min(3, n))
    main = g.nz >= MIN_NZ_MAIN and g.age > MIN_AGE_MAIN

    if main:
        ts = theil_sen(d)
        if ts is None:
            return -math.inf, 0.0
        s, b = ts
        level = 0.5 * math.exp(b + (n - 1) * s) + 0.5 * last3
        sess = RET_SESS_BASE if g.sess_missing else g.sess
        ret = clamp(1.0 + RET_FAV_W * (g.fav - RET_FAV_BASE) / RET_FAV_BASE
                    + RET_SESS_W * (sess - RET_SESS_BASE) / RET_SESS_SPAN,
                    RET_LO, RET_HI)
        growth = clamp(s * ret, G_LO, G_HI)
        projected = g.visits
        for t in range(1, HORIZON + 1):
            projected += level * (1.0 + growth) ** t
        score = math.log(projected / SCORE_TARGET) if projected > 0 else -math.inf

        # Change 1: a spike that fades -- the log slope after the peak is steeply negative.
        if g.age >= 5:
            mx = max(d)
            imx = d.index(mx)
            other = (sum(d) - mx) / float(n - 1) if n > 1 else 0.0
            spike = mx / (other + 10.0)
            if imx <= n - 3 and spike >= SPIKE_MIN:
                ps = post_peak_slope(d, imx)
                if ps is not None and ps <= POST_SLOPE_MAX:
                    score -= SPIKE_PENALTY
    else:
        level = d[-1] if g.age <= 1 else last3
        sess = NEW_SESS_BASE if g.sess_missing else g.sess
        fav_term = min(g.fav / NEW_FAV_BASE, NEW_CAP)
        # Change 2: the newborn favorites factor is squared.
        growth_multiple = (NEW_G
                           * (0.7 + 0.6 * fav_term ** 2)
                           * (0.8 + 0.4 * min(sess / NEW_SESS_BASE, NEW_CAP)))
        # Change 3: a gated climb multiplier -- rewards a ramp, never punishes a decline.
        if g.nz >= 2 and sess >= RAMP_SESS_GATE:
            ramp = d[g.last_nz] / d[g.first_nz]
            if ramp > 1.0:
                growth_multiple *= ramp * ramp
        projected = g.visits + HORIZON * level * growth_multiple
        score = math.log(projected / SCORE_TARGET) if projected > 0 else -math.inf
        # Round 3 (method A): day-1 quality bonus -- a newborn that on its
        # first day already draws a crowd, holds them for a very long
        # session, and gets favourited is an early breakout signal.
        if g.age <= 1 and sess >= 25 and g.fav >= 0.05 and d[-1] >= 500:
            score += 1.1

    # Change 4: an implausibly high favorites share is a warning, in both branches.
    if g.fav >= FAV_PENALTY_T:
        score -= FAV_PENALTY
    return score, level


def rank(snapshot):
    games = [Game(raw) for raw in snapshot.get("games", [])]
    budget = pick_budget(games)
    if budget <= 0:
        return []
    scored = []
    for g in games:
        if g.visits < VISIT_CAP:
            score, level = score_game(g)
            if score > 0.0:
                scored.append((score, level, g.id))
    # score desc, then level desc, then id ascending
    scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
    return [row[2] for row in scored[:budget]]


def run_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    payload = json.dumps({"ranked": picks}, separators=(",", ":"), ensure_ascii=False)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(payload + "\n")


def main():
    argv = sys.argv[1:]
    if len(argv) >= 2:
        run_file(argv[0], argv[1])
        return
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        run_file(os.path.join(in_dir, name), os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main()
