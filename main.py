#!/usr/bin/env python3
"""Undervisited Radar -- rank the next Roblox breakout (make.fun program/v1).

Python 3.13, standard library only, fully deterministic: no randomness, no
clock, no dict-iteration-order dependence.  Each heat reads the single
<id>.in JSON snapshot from the input directory and writes {"ranked": [...]}
to <id>.out in the output directory.  The container mounts /input and
/output; the process driver passes the same directories through
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.

Method (faithful implementation of the synthesis brief; the constants below
are fitted values and must not be retuned):

* Main branch (>= 5 nonzero days and age > 4): Theil-Sen slope on log daily
  visits, robust intercept, level = 0.5 * fitted level + 0.5 * last-3-day
  mean, a retention multiplier on the slope, growth clamped to
  [-0.02, 0.20], 30-day exponential projection, score = ln(projected/1e5).
* Newborn branch (fewer than 5 nonzero days or age <= 4): recent level
  (last day when age <= 1) times a growth factor G with fav/sess
  multipliers, 30-day linear projection, same score scale.
* Decayed-spike penalty: main-branch games age >= 5 whose peak day is
  >= 3x the other days and sits at index <= n-3 with the following days
  averaging < 0.35 of the peak lose 1.5 from their score.  Newborns are
  exempt; no other explicit spike handling is applied.
* Week type: drift (median Theil-Sen slope of games with visits >= 25000)
  and mr (median second-half / first-half visit ratio) classify the week;
  oldg and plat only cross-check the gray zone around the empty-list rule.
* Pick caps: viral 10, normal 5, quiet 3, none 0 (empty list), gray 2.
  Only games with score > 0 are emitted; shortfalls are not backfilled.
"""

import json
import math
import os
import statistics

# ---- constants (synthesis brief; fitted values, do not retune) ----
TARGET = 100000.0           # breakout line: projected visits after 30 days
VISIT_CAP = 25000           # candidates: visits strictly below this
HORIZON = 30                # projection horizon in days

RET_FAV_WEIGHT = 0.25       # retention multiplier: favorites term
RET_FAV_BASE = 0.05
RET_SESS_WEIGHT = 0.125     # retention multiplier: session term
RET_SESS_BASE = 13.0
RET_SESS_SCALE = 7.0
RET_MIN, RET_MAX = 0.6, 1.4
GROWTH_MIN, GROWTH_MAX = -0.02, 0.20

NEW_G = 2.5                 # newborn branch growth factor
NEW_FAV_BASE = 0.07
NEW_FAV_CAP = 1.5
NEW_SESS_BASE = 18.0
NEW_SESS_CAP = 1.5

DRIFT_NONE = -0.018         # week classification thresholds (main rule)
MR_NONE = 0.92
MR_VIRAL = 1.15
MR_NORMAL = 1.00

OLDG_STRONG = 0.92          # gray-zone cross-check thresholds
PLAT_STRONG = 1.08
OLDG_EXTREME = 0.90
PLAT_EXTREME = 1.02
OLDG_MIN_SAMPLE = 20

SPIKE_MIN_RATIO = 3.0       # decayed-spike penalty (main branch, age >= 5)
SPIKE_POST_MAX = 0.35
SPIKE_PENALTY = 1.5

PICK_CAPS = {"viral": 10, "normal": 5, "quiet": 3, "none": 0, "gray": 2}


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    return statistics.median(xs) if xs else None


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def ts_slope(d):
    """Theil-Sen slope of ln(daily visits) over the nonzero days.

    Median of (ln d[j] - ln d[i]) / (j - i) over all nonzero index pairs
    i < j.  None when fewer than two nonzero days (no pair exists).
    """
    nz = [i for i, x in enumerate(d) if x > 0]
    if len(nz) < 2:
        return None
    logs = [math.log(d[i]) for i in nz]
    slopes = []
    for a in range(len(nz)):
        for b in range(a + 1, len(nz)):
            slopes.append((logs[b] - logs[a]) / (nz[b] - nz[a]))
    return statistics.median(slopes)


def decayed_spike(d):
    """True for a decayed spike: a day >= 3x the other days' mean (+10)
    that sits at index <= n-3 and whose following days average < 0.35 of
    the spike day (+1).  Windows scale with n; only used on the main
    branch with age >= 5.
    """
    n = len(d)
    if n < 3:
        return False
    mx = max(d)
    imx = d.index(mx)  # first occurrence
    if imx > n - 3:
        return False
    other = (sum(d) - mx) / (n - 1)
    if mx / (other + 10.0) < SPIKE_MIN_RATIO:
        return False
    post = d[imx + 1:]  # nonempty: imx <= n - 3
    return _mean(post) / (mx + 1.0) < SPIKE_POST_MAX


def game_score(g):
    """Return (score, level) for one candidate game.

    score = ln(projected / TARGET), guarded against projected <= 0 so an
    extreme snapshot cannot raise math.log(0); level is the tie-break key
    (the fitted level on the main branch, level2 on the newborn branch).
    All windows scale with the actual series length n (ex1 has 7 days).
    """
    d = g.get("daily_visits") or []
    n = len(d)
    visits = float(g.get("visits") or 0)
    favorites = g.get("favorites")
    fav = float(favorites) / visits if favorites is not None and visits > 0 else 0.0
    sess_raw = g.get("avg_session_min")
    age = g.get("days_since_release") or 0
    nz = [i for i, x in enumerate(d) if x > 0]
    last3 = d[max(0, n - 3):]
    penalty = 0.0

    if len(nz) >= 5 and age > 4:
        # Main branch: robust slope, robust intercept, blended level.
        s = ts_slope(d)
        assert s is not None  # len(nz) >= 5 guarantees at least one pair
        b = statistics.median([math.log(d[i]) - s * i for i in nz])
        l_fit = math.exp(b + (n - 1) * s)
        level = 0.5 * l_fit + 0.5 * _mean(last3)
        # Missing session counts as the baseline (its ret term is zero).
        sess = float(sess_raw) if sess_raw is not None else RET_SESS_BASE
        ret = _clamp(
            1.0
            + RET_FAV_WEIGHT * (fav - RET_FAV_BASE) / RET_FAV_BASE
            + RET_SESS_WEIGHT * (sess - RET_SESS_BASE) / RET_SESS_SCALE,
            RET_MIN,
            RET_MAX,
        )
        growth = _clamp(s * ret, GROWTH_MIN, GROWTH_MAX)
        base = 1.0 + growth
        projected = visits + sum(level * base ** t for t in range(1, HORIZON + 1))
        # Explicit decayed-spike penalty: main branch only, age >= 5.
        if age >= 5 and decayed_spike(d):
            penalty = SPIKE_PENALTY
    else:
        # Newborn branch: current level times a growth factor, no slope fit.
        level = float(d[n - 1]) if age <= 1 and n > 0 else _mean(last3)
        # Missing session counts as the newborn baseline.
        sess = float(sess_raw) if sess_raw is not None else NEW_SESS_BASE
        factor = (
            NEW_G
            * (0.7 + 0.6 * min(fav / NEW_FAV_BASE, NEW_FAV_CAP))
            * (0.8 + 0.4 * min(sess / NEW_SESS_BASE, NEW_SESS_CAP))
        )
        projected = visits + HORIZON * level * factor

    score = math.log(projected / TARGET) if projected > 0 else float("-inf")
    return score - penalty, level


def week_metrics(games):
    """Week-level signals over ALL games (not just candidates).

    drift: median TS slope of games with visits >= 25000 (games with fewer
           than 2 nonzero days do not participate).
    mr:    median of second-half / first-half sums over games whose first
           half sums to more than 20; halves split at n // 2.
    oldg:  median of (second + 20) / (first + 20) over games age >= 90;
           with fewer than 20 such games it degrades to the same median
           over all games and the gray-zone review becomes advisory only.
    plat:  total second-half visits / total first-half visits.
    """
    slopes = []
    ratios = []
    old_ratios = []
    all_ratios = []
    first_total = 0.0
    second_total = 0.0
    for g in games:
        d = g.get("daily_visits") or []
        half = len(d) // 2
        first = float(sum(d[:half]))
        second = float(sum(d[half:]))
        first_total += first
        second_total += second
        smoothed = (second + 20.0) / (first + 20.0)
        all_ratios.append(smoothed)
        if (g.get("visits") or 0) >= VISIT_CAP:
            s = ts_slope(d)
            if s is not None:
                slopes.append(s)
        if first > 20.0:
            ratios.append(second / first)
        if (g.get("days_since_release") or 0) >= 90:
            old_ratios.append(smoothed)
    oldg_weak = len(old_ratios) < OLDG_MIN_SAMPLE
    return {
        "drift": _median(slopes),
        "mr": _median(ratios),
        "oldg": _median(old_ratios) if not oldg_weak else _median(all_ratios),
        "plat": second_total / first_total if first_total > 0 else 1.0,
        "oldg_weak": oldg_weak,
    }


def _classify_mr(mr):
    if mr is None:
        return "quiet"
    if mr >= MR_VIRAL:
        return "viral"
    if mr >= MR_NORMAL:
        return "normal"
    return "quiet"


def decide_week(m):
    """Return (label, pick_cap, gray_used) from the week metrics.

    Main rule: drift <= -0.018 AND mr < 0.92 -> no-breakout week (empty).
    Gray zone (only when the AND is split or the cross-checks strongly
    oppose): see the brief's table.  Empty lists are never decided by
    game-score thresholds.
    """
    drift = m["drift"]
    mr = m["mr"]
    oldg = m["oldg"]
    plat = m["plat"]
    c1 = drift is not None and drift <= DRIFT_NONE
    c2 = mr is not None and mr < MR_NONE
    if c1 and c2:
        if (
            not m["oldg_weak"]
            and oldg is not None
            and oldg >= OLDG_STRONG
            and plat >= PLAT_STRONG
        ):
            # Both AND legs hold but the cross-checks strongly oppose:
            # treat as a quiet week and emit the top 2.
            return "gray", PICK_CAPS["gray"], True
        return "none", PICK_CAPS["none"], False
    if c1 != c2:
        if m["oldg_weak"]:
            # Cross-checks unreliable: the main rule alone decides.
            label = _classify_mr(mr)
            return label, PICK_CAPS[label], False
        if (oldg is not None and oldg < OLDG_EXTREME) or plat < PLAT_EXTREME:
            # One AND leg plus an extreme-low cross-check: empty list.
            return "none", PICK_CAPS["none"], True
        return "gray", PICK_CAPS["gray"], True
    label = _classify_mr(mr)
    return label, PICK_CAPS[label], False


def solve(snapshot):
    games = snapshot.get("games") or []
    label, cap, _gray = decide_week(week_metrics(games))
    if cap == 0:
        return {"ranked": []}
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= VISIT_CAP:
            continue
        score, level = game_score(g)
        scored.append((score, level, str(g.get("id"))))
    # Safety valve: nobody projected above the line -> empty list.
    if not any(s > 0.0 for s, _lv, _gid in scored):
        return {"ranked": []}
    # Score descending; ties by level descending, then id ascending.
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    picks = [gid for s, _lv, gid in scored[:cap] if s > 0.0]
    return {"ranked": picks}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return
    name = names[0]  # the harness mounts exactly one .in per heat
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    answer = solve(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer, separators=(",", ":")))


if __name__ == "__main__":
    main()
