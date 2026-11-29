#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads each .in file in MAKEFUN_INPUT_DIR (default /input): one UTF-8 JSON
line {"timestamps": [...], "values": [...]}.  Writes the matching .out file
in MAKEFUN_OUTPUT_DIR (default /output): one UTF-8 JSON line
{"label": ..., "onset_time": ...}.

Method (standard library only, deterministic, no clock, no randomness):
  1. Split off near-zero floor / dropout readings.  Inactive periods log
     values near zero regardless of the active baseline, so the cut is
     absolute (0.2) with a relative guard for low baselines, plus a
     relative gap-peel backup for floors that scale with the signal.
  2. Apply the insufficient-data rules on the active readings (floor
     excluded, glitches counted): fewer than 15 active readings, or an
     active span under 14 days, is insufficient_data.
  3. Remove isolated glitches (a reading far from both neighbours while
     the neighbours agree) for shape analysis only.
  4. Work in log10 space with robust window medians: estimate the
     baseline from the first part of the series, find the first sustained
     departure, then separate spike_recovery (elevation that returns most
     of the way to baseline) from sustained_rise (still rising at the
     end) and step_stable (rises then plateaus).  A departure seen only
     in the last few elevated readings with a short tail is
     insufficient_data (rule C); a brief decaying transient is no_change.
     A short elevation the bin medians miss is found as a run of
     elevated readings (spike_run_check); a restart transient (brief
     elevation just after a long gap) is not a spike.  For a sustained
     rise the onset is refined with a two-line breakpoint fit, since a
     slow-starting rise crosses any level threshold days late.
  5. Onset is the midpoint between the last baseline reading and the
     first clearly elevated reading that starts a sustained run, refined
     for sustained rises as above.
"""

import json
import math
import os

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- small numeric helpers -------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def window_median(ts, ys, t0, t1):
    vals = [y for t, y in zip(ts, ys) if t0 <= t <= t1]
    if not vals:
        return None
    return median(vals)




# --- floor / dropout handling ----------------------------------------------

def floor_cut(values):
    """Absolute cut for near-zero floor readings, guarded for low baselines.

    Floor readings sit near zero (observed 0.02-0.2) whatever the active
    baseline (0.27-78 in the dev set).  If the active level itself is low,
    the cut drops to half the active median so real readings survive.
    """
    above = [v for v in values if v >= 0.2]
    if not above:
        return None  # no reading clears 0.2: caller falls back to all-active
    return min(0.2, 0.5 * median(above))


def relative_peel(pairs):
    """Peel a low cluster that is clearly a scaled floor, not a step.

    Only fires when the low cluster is separated from the rest by a wide
    log gap, sits at <10% of the upper median, and is temporally
    interleaved with the upper readings (dropouts), which a step's
    pre-change baseline never is.
    """
    if len(pairs) < 6:
        return pairs
    ys = sorted(math.log10(v) for _, v in pairs)
    n = len(ys)
    for j in range(n - 1):
        if ys[j + 1] - ys[j] < 0.35:
            continue
        lower = [v for _, v in pairs if math.log10(v) <= ys[j]]
        upper = [v for _, v in pairs if math.log10(v) > ys[j]]
        if len(lower) < 2 or len(upper) < 3:
            return pairs
        if max(lower) > 0.1 * median(upper):
            return pairs
        lt = [t for t, v in pairs if math.log10(v) <= ys[j]]
        ut = [t for t, v in pairs if math.log10(v) > ys[j]]
        # interleaved in time? (a step's lower cluster is all before)
        if min(ut) < max(lt) and max(ut) > min(lt):
            cut = ys[j]
            return [(t, v) for t, v in pairs if math.log10(v) > cut]
        return pairs
    return pairs


# --- glitch removal (shape analysis only) ----------------------------------

def clean_glitches(ts, ys):
    """Drop isolated readings far from both neighbours (neighbours agree).

    Returns the indices to keep.  Glitches still count as active readings
    for the insufficient-data rules; they are only excluded from shape.
    """
    n = len(ys)
    if n < 5:
        return list(range(n))
    keep = []
    for i in range(n):
        if i == 0:
            a, b = ys[1], ys[2]
            if abs(ys[0] - 0.5 * (a + b)) > 0.5 and abs(a - b) < 0.25:
                continue
        elif i == n - 1:
            a, b = ys[n - 3], ys[n - 2]
            if abs(ys[n - 1] - 0.5 * (a + b)) > 0.5 and abs(a - b) < 0.25:
                continue
        else:
            a, b = ys[i - 1], ys[i + 1]
            if abs(ys[i] - a) > 0.45 and abs(ys[i] - b) > 0.45 \
                    and abs(a - b) < 0.25:
                continue
        keep.append(i)
    return keep


def noise_scale(ys):
    """Robust point-to-point noise of log values, in dex."""
    if len(ys) < 3:
        return 0.03
    diffs = [abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)]
    s = 1.4826 * median(diffs) / math.sqrt(2.0)
    return min(0.2, max(0.005, s))


def low_env(vals):
    """Median of the lowest fifth of values: the low operating level.

    A duty-cycle mimic raises the median and upper quantiles while its
    low level stays at the old baseline, so the low envelope is what
    must rise for a genuine change."""
    if not vals:
        return None
    svals = sorted(vals)
    k = max(1, (len(svals) + 4) // 5)
    return median(svals[:k])


def find_runs(ct, cy, thr):
    """Maximal runs of readings above thr, allowing one dip inside.

    Returns [(start_idx, end_idx), ...]; both ends are above thr.  A run
    ends at the second consecutive below-threshold reading (or the end
    of the series), so a lone noise dip does not split a real episode
    while an alternating duty cycle does split into short runs."""
    runs = []
    n = len(cy)
    i = 0
    while i < n:
        if cy[i] <= thr:
            i += 1
            continue
        a = i
        b = i
        dip = -1
        j = i + 1
        while j < n:
            if cy[j] > thr:
                b = j
                j += 1
            elif dip < 0 and j + 1 < n and cy[j + 1] > thr:
                dip = j
                j += 1
            else:
                break
        runs.append((a, b))
        i = b + 1
    return runs


def gap_resumes(at, min_gap=5.0):
    """Times readings resume after a gap of >= min_gap days."""
    return [at[i + 1] for i in range(len(at) - 1)
            if at[i + 1] - at[i] >= min_gap]


def spike_run_check(ct, cy, a, b, b0, t_dep, t_read, resumes):
    """Is the elevated run cy[a..b] a genuine spike?  Returns the onset
    (midpoint before the run) or None.

    A genuine spike is a multi-reading, multi-day elevation that
    recovers most of the way toward the earlier baseline.  The episode
    runs from the first reading above the low threshold (b0 + t_read)
    to the first reading after the peak that falls below the
    half-recovery level (b0 + half the peak excess), so a partial
    recovery still ends the episode.  The episode must last at least
    5 days, the low operating level must rise in the middle of it
    (duty-cycle guard), and the readings after it must stay near the
    recovered level.  A brief elevation starting just after a long gap
    is a restart transient, not a spike."""
    if b - a + 1 < 5:
        return None
    peak = max(cy[a:b + 1])
    if peak - b0 < max(2.0 * t_dep, 0.12):
        return None
    pk = a + cy[a:b + 1].index(peak)
    rec = b0 + 0.5 * (peak - b0)
    ep_end = None
    for j in range(pk + 1, len(cy)):
        if cy[j] <= rec:
            ep_end = j
            break
    if ep_end is None:
        return None  # never fell back: no recovery observed
    dur = ct[ep_end] - ct[a]
    if dur < 5.0:
        return None
    # recovery: the readings after the episode stay near the recovered
    # level (below the half-recovery level)
    post = cy[ep_end:ep_end + 5]
    if len(post) >= 2 and median(post) > rec:
        return None
    # restart transient: a short episode starting just after a long gap
    if dur < 8.0:
        for g in resumes:
            if 0.0 <= ct[a] - g <= 5.0:
                return None
    # duty-cycle guard over the middle half of the episode (by time;
    # by run index when a gap leaves the middle empty)
    mid = [y for t, y in zip(ct, cy)
           if ct[a] + 0.25 * dur <= t <= ct[a] + 0.75 * dur]
    if len(mid) < 3:
        m0 = a + (b - a) // 4
        m1 = b - (b - a) // 4
        mid = cy[m0:m1 + 1]
    le = low_env(mid)
    if le is None or le <= b0 + 0.5 * t_dep:
        return None
    return 0.5 * (ct[a - 1] + ct[a]) if a > 0 else ct[a]


def refine_onset_rise(ct, cy, anchor_onset):
    """Two-line breakpoint refinement of a sustained rise's onset.

    A slow-starting rise (exponential, two-stage, low baseline) crosses
    any level threshold days after it really starts, but its log slope
    changes at the onset.  Fit one least-squares line before and one
    after each candidate split near the anchor and take the split with
    the least total squared error.  Returns the refined onset, or None
    to keep the anchor."""
    n = len(ct)
    w0 = anchor_onset - 20.0
    w1 = anchor_onset + 15.0
    idx = [i for i in range(n) if w0 <= ct[i] <= w1]
    if len(idx) < 12:
        return None
    ts = [ct[i] for i in idx]
    ys = [cy[i] for i in idx]
    m = len(ts)
    # prefix sums for O(1) least-squares SSE of any interval
    st = [0.0] * (m + 1)
    sy = [0.0] * (m + 1)
    stt = [0.0] * (m + 1)
    sty = [0.0] * (m + 1)
    syy = [0.0] * (m + 1)
    for k in range(m):
        st[k + 1] = st[k] + ts[k]
        sy[k + 1] = sy[k] + ys[k]
        stt[k + 1] = stt[k] + ts[k] * ts[k]
        sty[k + 1] = sty[k] + ts[k] * ys[k]
        syy[k + 1] = syy[k] + ys[k] * ys[k]

    def sse(lo, hi):
        """SSE of the least-squares line over idx[lo:hi]."""
        cnt = hi - lo
        if cnt < 2:
            return 0.0
        mt = (st[hi] - st[lo]) / cnt
        my = (sy[hi] - sy[lo]) / cnt
        sxx = (stt[hi] - stt[lo]) - cnt * mt * mt
        sxy = (sty[hi] - sty[lo]) - cnt * mt * my
        syy_ = (syy[hi] - syy[lo]) - cnt * my * my
        if sxx <= 1e-12:
            return max(0.0, syy_)
        return max(0.0, syy_ - sxy * sxy / sxx)

    def slope(lo, hi):
        cnt = hi - lo
        if cnt < 2:
            return 0.0
        mt = (st[hi] - st[lo]) / cnt
        my = (sy[hi] - sy[lo]) / cnt
        sxx = (stt[hi] - stt[lo]) - cnt * mt * mt
        sxy = (sty[hi] - sty[lo]) - cnt * mt * my
        if sxx <= 1e-12:
            return 0.0
        return sxy / sxx

    lo_t = anchor_onset - 12.0
    hi_t = anchor_onset + 1.0
    cands = []
    for k in range(1, m):
        onset = 0.5 * (ts[k - 1] + ts[k])
        if onset < lo_t or onset > hi_t:
            continue
        if k < 5 or m - k < 6:
            continue
        if ts[k - 1] - ts[0] < 4.0 or ts[-1] - ts[k] < 8.0:
            continue
        err = sse(0, k) + sse(k, m)
        cands.append((err, k, onset))
    if not cands:
        return None
    best_err = min(c[0] for c in cands)
    best = min(cands, key=lambda c: c[0])
    # A linear-in-value rise is concave in log space, so the least-squares
    # kink lands mid-rise; the true onset has a flat before-segment and
    # a nearly-as-good fit.  Take the earliest split that fits nearly
    # as well and whose before-segment is flat.
    s_before_best = slope(0, best[1])
    flat_cap = max(0.002, 0.5 * s_before_best)
    early = [c for c in cands
             if c[0] <= 1.25 * best_err and slope(0, c[1]) <= flat_cap]
    if early:
        pick = min(early, key=lambda c: c[2])
    else:
        pick = best
    err, k, onset = pick
    s_before = slope(0, k)
    s_after = slope(k, m)
    if s_after < 0.004 or s_after - s_before < 0.004:
        return None
    # the two-line fit must beat a single line over the window
    if best_err > 0.9 * sse(0, m):
        return None
    return onset


# --- classification ---------------------------------------------------------

def classify(timestamps, values):
    """Return (label, onset_time or None)."""
    n = len(timestamps)
    if n < 4:
        return "insufficient_data", None

    cut = floor_cut(values)
    if cut is None:
        active = list(zip(timestamps, values))
    else:
        active = [(t, v) for t, v in zip(timestamps, values) if v >= cut]
    active = relative_peel(active)

    # Rule A: fewer than 15 active readings (glitches count as active).
    if len(active) < 15:
        return "insufficient_data", None
    at = [p[0] for p in active]
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    ys = [math.log10(v) for _, v in active]
    keep = clean_glitches(at, ys)
    ct = [at[i] for i in keep]
    cy = [ys[i] for i in keep]
    if len(ct) < 10:  # glitch filter ate too much; fall back to active
        ct, cy = at, ys
    if len(ct) < 10:
        return "insufficient_data", None

    s = noise_scale(cy)
    t_dep = min(0.15, max(0.06, 2.0 * s))   # bin-median departure threshold
    t_read = min(0.15, max(0.07, 2.5 * s))  # single-reading elevation
    t0, t1 = ct[0], ct[-1]
    span = t1 - t0

    # --- time bins with robust levels -------------------------------------
    nb = 8
    width = span / nb if span > 0 else 1.0
    bin_level = [None] * nb
    bin_start = [None] * nb
    for b in range(nb):
        lo = t0 + b * width
        hi = t0 + (b + 1) * width if b < nb - 1 else t1 + 1e-9
        vals = [y for t, y in zip(ct, cy) if lo <= t < hi]
        if vals:
            bin_level[b] = median(vals)
            bin_start[b] = lo
    filled = [b for b in range(nb) if bin_level[b] is not None]
    if len(filled) < 2:
        return "no_change", None

    # Baseline for departure detection: median of the readings in the
    # first 30% of the span (a median over readings, not over bin
    # medians, so one low or high bin cannot drag it).
    early_vals = [y for t, y in zip(ct, cy) if t <= t0 + 0.30 * span]
    if len(early_vals) >= 6:
        b0_early = median(early_vals)
    else:
        b0_early = median(cy[:max(6, len(ct) // 5)])
    late_vals = [y for t, y in zip(ct, cy) if t >= t1 - 0.25 * span]
    b1 = median(late_vals) if late_vals else bin_level[filled[-1]]
    # Peak level and its bin.
    bp = max(bin_level[b] for b in filled)
    jp = max(filled, key=lambda b: bin_level[b])

    # First bin whose median clearly departs from the early baseline.
    j0 = None
    for b in filled:
        if bin_level[b] > b0_early + t_dep:
            j0 = b
            break

    if j0 is None:
        # Second pass: a small step can hide when the early baseline is
        # inflated by noise.  Look for a bin that jumps clear of the
        # median of the three bins before it, with the end level also
        # clear of that local baseline.
        for b in filled:
            prev = [bin_level[x] for x in filled if x < b][-3:]
            if len(prev) < 2:
                continue
            loc = median(prev)
            if bin_level[b] > loc + t_dep and b1 > loc + t_dep:
                j0 = b
                break

    # Classification baseline: the level just before the departure
    # (median of the up-to-three non-empty bins before j0), which is
    # what a step or spike actually departs from.  Without a departure
    # this is just the early baseline.
    if j0 is not None:
        prev = [bin_level[x] for x in filled if x < j0][-3:]
        b0 = median(prev) if prev else b0_early
    else:
        b0 = b0_early

    def tail_check():
        """Rule C / unconfirmed tail: a clear upward departure only at
        the very end, with a short tail, is insufficient_data; a tail
        that decayed back most of the way to baseline is a transient
        (no_change).  Returns None when there is no trailing elevation
        or the tail is long and sustained (caller decides)."""
        k = 0
        for i in range(len(cy) - 1, -1, -1):
            if cy[i] > b0 + t_read:
                k += 1
            else:
                break
        if k < 2:
            return None
        first_elev_t = ct[len(cy) - k]
        # last active reading before the elevated tail (glitches included)
        pre = [x for x in at if x < first_elev_t]
        last_pre = pre[-1] if pre else first_elev_t
        mid = 0.5 * (last_pre + first_elev_t)
        tail_span = at[-1] - mid
        tail_vals = cy[len(cy) - k:]
        peak = max(tail_vals)
        # decaying tail?  The last readings fell most of the way from
        # the peak back toward baseline (a flat elevated tail stays
        # near its peak, so noise alone cannot trip this).
        last_med = median(tail_vals[-2:])
        if last_med < b0 + 0.5 * (peak - b0):
            return "no_change", None
        # a departure that cannot be confirmed (fewer than 7
        # post-onset readings or under 14 days of post-onset span)
        # is insufficient_data, not a change
        if tail_span < 14.0:
            return "insufficient_data", None
        return None

    if j0 is None:
        verdict = tail_check()
        if verdict is not None:
            return verdict
        # No bin departed, but a short elevation can hide inside bins:
        # look for a run of elevated readings.
        thr = b0 + t_read
        resumes = gap_resumes(at)
        for (a, b) in find_runs(ct, cy, thr):
            onset_r = spike_run_check(ct, cy, a, b, b0, t_dep, t_read,
                                      resumes)
            if onset_r is not None:
                return "spike_recovery", round(onset_r, 4)
            # a run that reaches the end, lasts 14+ days and whose low
            # level rose is a confirmed late change (step or rise)
            if b == len(cy) - 1 and ct[b] - ct[a] >= 14.0 \
                    and b - a + 1 >= 7:
                run_vals = cy[a:b + 1]
                if max(run_vals) - b0 >= t_dep:
                    le = low_env(run_vals)
                    if le is not None and le > b0 + 0.5 * t_dep:
                        q = len(run_vals) // 4
                        mid_lvl = median(run_vals[q:2 * q]) \
                            if q >= 1 else run_vals[0]
                        late_lvl = median(run_vals[3 * q:]) \
                            if q >= 1 else run_vals[-1]
                        onset_r = 0.5 * (ct[a - 1] + ct[a]) \
                            if a > 0 else ct[a]
                        if late_lvl - mid_lvl > max(0.04, 1.2 * s):
                            return "sustained_rise", round(onset_r, 4)
                        return "step_stable", round(onset_r, 4)
        return "no_change", None

    # --- onset: first sustained elevated reading --------------------------
    # Search only near the departure bin (the baseline drifts and has
    # noise excursions far earlier that must not anchor the onset).
    # "Elevated" is part-way from the higher of the two baselines
    # toward the peak; the next reading must be elevated too, so a lone
    # noise excursion cannot fire.  Onset is the midpoint of that
    # reading and its predecessor.
    peak_excess = bp - b0

    def find_onset():
        """Return (onset, anchor_idx): the first sustained elevated
        reading near the departure bin, and its index."""
        base = max(b0_early, b0)
        thr = base + max(0.5 * t_dep, 0.15 * peak_excess)
        run_thr = base + 0.5 * (thr - base)
        search_from = bin_start[j0] - 0.5 * width
        for i in range(len(ct)):
            if ct[i] < search_from or cy[i] <= thr:
                continue
            if i + 1 < len(cy) and cy[i + 1] > thr:
                return (0.5 * (ct[i - 1] + ct[i]) if i > 0 else ct[i], i)
            nxt = [cy[j] for j in range(i + 1, min(i + 4, len(cy)))]
            if sum(1 for y in nxt if y > run_thr) >= 2:
                return (0.5 * (ct[i - 1] + ct[i]) if i > 0 else ct[i], i)
        anchor = next((i for i in range(len(ct))
                       if ct[i] >= bin_start[j0]), len(ct) - 1)
        return (0.5 * (ct[anchor - 1] + ct[anchor]) if anchor > 0
                else ct[anchor], anchor)

    onset, anchor_idx = find_onset()
    # keep onset inside the raw input time range
    onset = min(max(onset, timestamps[0]), timestamps[-1])

    # --- confirmation: enough post-onset readings and span ----------------
    post_active = [x for x in at if x >= onset]
    post_span = at[-1] - onset if post_active else 0.0
    if len(post_active) < 7 or post_span < 14.0:
        # A brief decaying transient is no_change; anything else
        # unconfirmed is insufficient_data.
        verdict = tail_check()
        if verdict is not None:
            return verdict
        # unconfirmed departure that is not just the tail: still
        # insufficient_data unless it decayed back to baseline
        if b1 - b0 < 0.5 * t_dep:
            return "no_change", None
        return "insufficient_data", None

    peak_excess = bp - b0
    end_excess = b1 - b0

    if peak_excess < t_dep:
        return "no_change", None

    # --- spike vs rise/step ------------------------------------------------
    if end_excess <= 0.5 * peak_excess and jp < filled[-1]:
        # Elevation returned most of the way to baseline: a spike
        # candidate.  Find the elevated run holding the anchor reading
        # and vet it (duration, recovery, duty-cycle guard, and the
        # restart-transient veto in spike_run_check).
        thr = b0 + t_read
        run = None
        for (a, b) in find_runs(ct, cy, thr):
            if a <= anchor_idx <= b:
                run = (a, b)
                break
        if run is None:
            for (a, b) in find_runs(ct, cy, thr):
                if a >= anchor_idx:
                    run = (a, b)
                    break
        if run is None:
            return "no_change", None
        onset_s = spike_run_check(ct, cy, run[0], run[1], b0, t_dep,
                                  t_read, gap_resumes(at))
        if onset_s is None:
            return "no_change", None
        return "spike_recovery", round(onset_s, 4)

    if end_excess >= t_dep:
        # Rise or step.  Guard against a duty-cycle mimic: the low
        # operating level must have risen too (a low quantile, not the
        # median, since a duty shift moves the median while the low
        # level stays put).
        q_start = low_env([y for t, y in zip(ct, cy)
                           if t <= t0 + 0.30 * span])
        q_end = low_env([y for t, y in zip(ct, cy)
                         if t >= t1 - 0.25 * span])
        if q_start is None or q_end is None \
                or q_end - q_start < 0.5 * t_dep:
            return "no_change", None
        # Still rising at the end?  Compare the final 15% of the
        # post-onset span with the preceding 15%.
        pspan = t1 - onset
        late15 = window_median(ct, cy, t1 - 0.15 * pspan, t1)
        prev15 = window_median(ct, cy, t1 - 0.30 * pspan, t1 - 0.15 * pspan)
        mid40 = window_median(ct, cy, onset + 0.35 * pspan,
                              onset + 0.55 * pspan)
        late20 = window_median(ct, cy, onset + 0.80 * pspan, t1)
        rising = False
        if late15 is not None and prev15 is not None:
            if late15 - prev15 > max(0.04, 1.2 * s):
                rising = True
        if (not rising and late20 is not None and mid40 is not None
                and late15 is not None and prev15 is not None):
            if late20 - mid40 > max(0.05, 1.5 * s) \
                    and late15 - prev15 > 0.02:
                rising = True
        if rising:
            refined = refine_onset_rise(ct, cy, onset)
            if refined is not None:
                onset = refined
            return "sustained_rise", round(onset, 4)
        return "step_stable", round(onset, 4)

    # Weak partial elevation, not a confirmed change.
    return "no_change", None


# --- entry point ------------------------------------------------------------

def process(data):
    ts = data.get("timestamps")
    vs = data.get("values")
    if not isinstance(ts, list) or not isinstance(vs, list) \
            or len(ts) != len(vs) or len(ts) == 0:
        return {"label": "insufficient_data", "onset_time": None}
    try:
        ts = [float(x) for x in ts]
        vs = [float(x) for x in vs]
    except (TypeError, ValueError):
        return {"label": "insufficient_data", "onset_time": None}
    if any(not math.isfinite(x) for x in ts + vs):
        return {"label": "insufficient_data", "onset_time": None}
    label, onset = classify(ts, vs)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                line = fh.read().strip()
            data = json.loads(line) if line else {}
        except (OSError, ValueError):
            data = {}
        result = process(data)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
