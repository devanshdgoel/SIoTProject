"""
fig41_coverage.py   ->  Fig. 4.1

MESSAGE. What ran, when, and where it stopped. Six independent streams on one
timeline, with every gap drawn rather than averaged away, and the longest outage
named on the figure instead of buried in a percentage.

SELECTION RULE. None. Every observation in the database is binned into hours;
an hour is filled if any reading of that stream carries its timestamp. The
events strip under the streams shows every detected episode, not a sample.

Run:  python figures/fig41_coverage.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from storage.database import Database             # noqa: E402
import _style as S                                # noqa: E402

HOUR = 3600

# (row label, SQL predicate over observations, colour). Kept as predicates
# rather than a fixed metric list so adding a sensor to a node shows up here
# without this script being edited.
STREAMS = [
    ("Bedroom CO2, T, RH",
     "source='scd40' AND location='bedroom' AND metric='co2_ppm'", S.MEASURED),
    ("Bedroom particles (PMS5003)",
     "source='scd40' AND location='bedroom' AND metric='pm2_5'", S.COUPLED),
    ("Desk CO2, T, RH",
     "source='scd40' AND location='desk' AND metric='co2_ppm'", S.MEASURED),
    ("Ring (Ultrahuman)",
     "source='ultrahuman' AND metric='hr_bpm'", S.VENTILATED),
    ("Weather and air (Open-Meteo)",
     "source='open_meteo' AND metric='wind_ms' AND kind!='forecast'", S.SEALED),
    ("Reference PM (DEFRA AURN)",
     "source='aurn' AND metric='pm2_5'", S.MODEL),
]

EVENTS = [("Decays fitted", "decay_events", S.SEALED),
          ("Episodes detected", "episodes", S.VENTILATED)]


def hours_present(db, predicate):
    with db.conn() as c:
        return {int(r[0]) for r in c.execute(
            "SELECT DISTINCT ts/%d FROM observations WHERE %s" % (HOUR, predicate))}


def longest_gap(hours, lo, hi):
    """The longest run of empty hours inside the stream's own lifetime."""
    if not hours:
        return None
    first, last = min(hours), max(hours)
    best, run, start, best_start = 0, 0, None, None
    for h in range(first, last + 1):
        if h in hours:
            run, start = 0, None
        else:
            if start is None:
                start = h
            run += 1
            if run > best:
                best, best_start = run, start
    return None if best == 0 else (best_start, best)


def main():
    S.use()
    db = Database("data/siot.db")

    with db.conn() as c:
        lo = int(c.execute("SELECT MIN(ts) FROM observations").fetchone()[0]) // HOUR
        hi = int(c.execute(
            "SELECT MAX(ts) FROM observations WHERE kind!='forecast'"
        ).fetchone()[0]) // HOUR

    fig, (ax, ax_e) = plt.subplots(
        2, 1, figsize=(S.FULL_W, 3.0), sharex=True,
        gridspec_kw={"height_ratios": [3.1, 1.0], "hspace": 0.22})

    rows, worst = [], None
    for i, (label, pred, colour) in enumerate(STREAMS):
        hrs = hours_present(db, pred)
        inside = sorted(h for h in hrs if lo <= h <= hi)
        y = len(STREAMS) - 1 - i
        for h in inside:
            ax.add_patch(plt.Rectangle(
                (mdates.date2num(pd.Timestamp(h * HOUR, unit="s", tz="UTC")),
                 y - 0.32), 1.0 / 24.0, 0.64, facecolor=colour, lw=0, zorder=3))
        span = (max(inside) - min(inside) + 1) if inside else 0
        gap = longest_gap(set(inside), lo, hi)
        pct = 100.0 * len(inside) / span if span else 0.0
        ax.text(mdates.date2num(pd.Timestamp(lo * HOUR, unit="s", tz="UTC")) - 0.4,
                y, label, fontsize=6.5, ha="right", va="center", color="#222222")
        ax.text(mdates.date2num(pd.Timestamp((hi + 1) * HOUR, unit="s", tz="UTC")) + 0.3,
                y, "%.1f%% of %.0f d" % (pct, span / 24.0), fontsize=6.5,
                ha="left", va="center", color="#555555")
        rows.append([label, len(inside), round(span / 24.0, 1), round(pct, 2),
                     "" if gap is None else "%d h from %s"
                     % (gap[1], pd.Timestamp(gap[0] * HOUR, unit="s", tz="UTC")
                        .strftime("%Y-%m-%d %H:%M"))])
        if gap is not None and (worst is None or gap[1] > worst[2]):
            worst = (label, y, gap[1], gap[0])
        print("  %-30s %5d h over %4.1f d, %5.1f%%%s"
              % (label, len(inside), span / 24.0, pct,
                 "" if gap is None else ", longest gap %d h from %s"
                 % (gap[1], pd.Timestamp(gap[0] * HOUR, unit="s", tz="UTC")
                    .strftime("%d %b %H:%M"))))

    if worst is not None:
        label, y, n_h, start = worst
        x0 = mdates.date2num(pd.Timestamp(start * HOUR, unit="s", tz="UTC"))
        x1 = mdates.date2num(pd.Timestamp((start + n_h) * HOUR, unit="s", tz="UTC"))
        ax.add_patch(plt.Rectangle((x0, y - 0.42), x1 - x0, 0.84, facecolor="none",
                                   edgecolor=S.ERROR, lw=0.8, zorder=5))
        ax.annotate("longest outage, %d h" % n_h, xy=((x0 + x1) / 2, y + 0.45),
                    xytext=((x0 + x1) / 2, len(STREAMS) - 0.2), fontsize=6.5,
                    color=S.ERROR, ha="center", va="bottom",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=S.ERROR,
                                    shrinkA=0, shrinkB=2))

    ax.set_ylim(-0.7, len(STREAMS) - 0.1)
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    S.tidy(ax, ygrid=False)
    S.panel(ax, "a", dx=-0.22, dy=1.10)

    # ------------------------------------------------------- events strip
    with db.conn() as c:
        for j, (label, table, colour) in enumerate(EVENTS):
            ts = [int(r[0]) for r in c.execute("SELECT start_ts FROM " + table)]
            y = len(EVENTS) - 1 - j
            ax_e.plot(
                [pd.Timestamp(t, unit="s", tz="UTC") for t in ts],
                [y] * len(ts), ls="none", marker="|", ms=5, mew=0.6,
                color=colour, zorder=3)
            ax_e.text(pd.Timestamp(lo * HOUR, unit="s", tz="UTC")
                      - pd.Timedelta(hours=10), y, "%s (%d)" % (label, len(ts)),
                      fontsize=6.5, ha="right", va="center", color="#222222")
            rows.append([label, len(ts), "", "", ""])

    ax_e.set_ylim(-0.6, len(EVENTS) - 0.4)
    ax_e.set_yticks([])
    ax_e.spines["left"].set_visible(False)
    ax_e.set_xlim(pd.Timestamp(lo * HOUR, unit="s", tz="UTC"),
                  pd.Timestamp((hi + 1) * HOUR, unit="s", tz="UTC"))
    ax_e.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax_e.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    S.tidy(ax_e, ygrid=False, xgrid=True)
    S.panel(ax_e, "b", dx=-0.22, dy=1.30)

    S.save(fig, "fig41_coverage", rows,
           ["stream", "hours_or_events", "span_days", "coverage_pct",
            "longest_gap"])

    total_d = (hi - lo + 1) / 24.0
    print("\n  CAPTION. Fig. 4.1. Coverage and events, %s to %s (%.1f days). (a) One "
          "row per stream, one block per hour in which that stream recorded "
          "anything; the percentage at the right is of that stream's own lifetime, "
          "not of the whole record, since the nodes and the particle sensor were "
          "added at different dates. The longest outage is boxed. (b) Every decay "
          "fitted and every episode detected, as a tick at the time it began."
          % (pd.Timestamp(lo * HOUR, unit="s", tz="UTC").strftime("%d %b"),
             pd.Timestamp(hi * HOUR, unit="s", tz="UTC").strftime("%d %b %Y"),
             total_d))


if __name__ == "__main__":
    main()
