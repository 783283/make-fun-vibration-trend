# Vibration Trend Classification and Onset Estimation

[![Competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/783283/make-fun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/783283/make-fun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
($20, deadline 2026-12-06 22:00 CST). Single-file Python 3 standard-library
program: `main.py` reads one JSON line `{"timestamps": [...], "values": [...]}`
per `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON
line `{"label": ..., "onset_time": ...}` per `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

## Results

- **Official dev examples: 8/8** — verified with the kit checker
  (`node kit/.../examples/reference/checker/main.ts` per case, dev-1…dev-8).
- **Synthetic suite: 34/34** — `python3 tests/synth.py` (34 generated cases
  with known ground truth, checked with the same official checker).
  Baseline before this round of fixes was 26/34.
- **Timing:** 30,000-reading case runs in ~0.17 s (cap is 1.2 s per case).
  Output is deterministic across runs.

## Method (all in log10 space, deterministic, no clock, no randomness)

1. **Floor / dropout removal.** Near-zero inactive readings are split off
   with an absolute cut (0.2, guarded to half the active median for low
   baselines), plus a relative gap-peel for floors that scale with the
   signal (a low cluster is only peeled when it is temporally interleaved
   with the upper readings, i.e. dropouts, not a step).
2. **Insufficient-data rules A/B** on the active readings (floor excluded,
   glitches counted): fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
3. **Glitch removal** (shape analysis only): an isolated reading far from
   both neighbours while the neighbours agree is dropped.
4. **Departure detection** with robust 8-bin medians: baseline from the
   first 30% of the span, first bin clearly above it, plus a second pass
   against the local pre-departure baseline for small steps.
5. **Rule C / unconfirmed tails.** A clear upward departure only at the
   very end with a short tail (under 14 days from the midpoint between
   the last pre-departure reading and the first elevated tail reading)
   is `insufficient_data` — unless the tail decayed most of the way back
   to baseline, which is a transient (`no_change`). The decay test uses
   the median of the last two tail readings against the half-recovery
   level, so noise on a flat elevated tail cannot trip it.
6. **Spike detection as elevated runs.** A short elevation can hide
   inside the 8-bin medians, so runs of readings above the low threshold
   (one dip tolerated) are examined directly. A run is a genuine
   `spike_recovery` when the episode — run start to the first reading
   after the peak below the half-recovery level — lasts ≥ 5 days, the
   low operating level rises in the middle of the episode (duty-cycle
   guard), and the readings after the episode stay near the recovered
   level. A brief elevation starting just after a ≥ 5-day gap is a
   restart transient, not a spike. A run that reaches the end, lasts
   ≥ 14 days and whose low level rose is a confirmed late change
   (step or rise).
7. **Duty-cycle guard.** Step/rise classification requires the *low
   operating level* (median of the lowest fifth of readings) to rise,
   not just the median — a duty-cycle shift moves the median while the
   low level stays put.
8. **Onset.** Midpoint between the last baseline reading and the first
   clearly elevated reading that starts a sustained run. For a
   `sustained_rise` the onset is refined with a two-line breakpoint fit
   (least-squares lines before/after each candidate split near the
   anchor, earliest near-best split with a flat before-segment): a
   slow-starting rise (exponential, two-stage, low baseline) crosses
   any level threshold days late, but its log slope changes at the
   onset. A plain lower threshold was rejected — dev-1's pre-onset
   drift makes it fire ~6 days early.

## Files

- `main.py` — the entry (26,190 bytes).
- `kit/` — the downloaded bounty kit (checker, rules, CLI).
- `tests/synth.py` — synthetic-case generator + runner (34 cases).
- `tests/scratch/` — diagnostics used during development
  (`diag.py`, `probe_spike.py`, `probe_refine.py`, `margins.py`,
  and `main.py.baseline-26-34`, the pre-fix version).
- `tests/work/` — generated synth inputs/outputs/references (regenerated
  on each `tests/synth.py` run).

## Status

Build and validate only — **not submitted**, no GitHub repo created,
no makefun bundle/check command run, no payment attempted.
