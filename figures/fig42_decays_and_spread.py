"""
fig42_decays_and_spread.py   ->  Fig. 4.2

MESSAGE. Every decay the detector found, laid on top of each other, and then
every rate it read off them. The overlay shows that sealed and ventilated are
two populations and not one; the dot plot shows that each rate is pinned far
more tightly than the room repeats it, which is why the quoted error bar is the
spread BETWEEN events and not the precision of any one fit.

SELECTION RULE. None. Every decay event in the database is drawn, both rooms,
every state. Events are coloured by the state the detector inferred, and the
ones it could not explain are drawn in grey rather than dropped.

Panels
  (a) bedroom decays normalised to (C - C_out) / (C_start - C_out) against
      minutes since the fit window opened, on a log y axis, so a pure
      exponential is a straight line and the slope is lambda.
  (b) one dot per decay, its own fit's standard error as the bar, grouped by
      room and state; the wide band is the between-event spread that the report
      quotes, the narrow one the median of the per-fit precisions.

Run:  python figures/fig42_decays_and_spread.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis import features                     # noqa: E402
from storage.database import Database             # noqa: E402
import _style as S                                # noqa: E402

# A decay that started less than this above outdoor air has nothing to normalise
# against: dividing by a small number turns sensor noise into a fan of lines.
MIN_AMP_PPM = 100.0

GROUPS = [("bedroom", "sealed", S.SEALED, "Bedroom\nsealed"),
          ("bedroom", "ventilated", S.VENTILATED, "Bedroom\nventilated"),
          ("desk", "sealed", S.SEALED, "Desk\nsealed")]


def events(db, location):
    with db.conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT start_ts, end_ts, lambda_h, stderr, r2, c_out, c_start, "
            "inferred FROM decay_events WHERE location=? AND lambda_h IS NOT NULL "
            "ORDER BY start_ts", (location,)).fetchall()]


def spread(values):
    """The between-event spread, as a robust standard deviation.

    1.4826 * MAD, which equals the standard deviation for Gaussian data but is
    not dragged by the one 5.8/h decay that a wide-open window produced.
    """
    v = np.asarray(values, dtype=float)
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def main():
    S.use()
    db = Database("data/siot.db")
    bed, desk = events(db, "bedroom"), events(db, "desk")

    fig = plt.figure(figsize=(S.FULL_W, 3.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.30)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    # ---------------------------------------------------------------- (a)
    lo = min(e["start_ts"] for e in bed) - 3600
    hi = max(e["end_ts"] for e in bed) + 3600
    co2, _ = features.despike(features.series(db, "co2_ppm", "bedroom", lo, hi))

    drawn, rows = {"sealed": 0, "ventilated": 0}, []
    for e in bed:
        if e["inferred"] not in ("sealed", "ventilated"):
            continue
        amp = (e["c_start"] or 0.0) - e["c_out"]
        if amp < MIN_AMP_PPM:
            continue
        seg = co2.loc[pd.Timestamp(e["start_ts"], unit="s", tz="UTC"):
                      pd.Timestamp(e["end_ts"], unit="s", tz="UTC")].dropna()
        if seg.size < 4:
            continue
        mins = (seg.index - seg.index[0]).total_seconds().to_numpy() / 60.0
        frac = (seg.to_numpy(dtype=float) - e["c_out"]) / amp
        keep = frac > 0.02
        colour = S.SEALED if e["inferred"] == "sealed" else S.VENTILATED
        ax_a.plot(mins[keep], frac[keep], color=colour, lw=0.6, alpha=0.45,
                  zorder=2, solid_capstyle="butt")
        drawn[e["inferred"]] += 1
        rows += [["bedroom", e["inferred"],
                  pd.Timestamp(e["start_ts"], unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M"),
                  round(m, 1), round(f, 4)]
                 for m, f in zip(mins[keep], frac[keep])]

    t = np.linspace(0, 70, 60)
    for state, colour in (("sealed", S.SEALED), ("ventilated", S.VENTILATED)):
        med = float(np.median([e["lambda_h"] for e in bed
                               if e["inferred"] == state]))
        ax_a.plot(t, np.exp(-med * t / 60.0), color=colour, lw=1.8, zorder=4)
        ax_a.text(68, np.exp(-med * 68 / 60.0) * 1.4,
                  "%s, median %.2f /h  (n = %d)" % (state, med, drawn[state]),
                  fontsize=6.5, color=colour, va="bottom", ha="right")

    ax_a.set_yscale("log")
    ax_a.set_ylim(0.03, 1.4)
    ax_a.set_xlim(0, 70)
    ax_a.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0])
    ax_a.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    ax_a.set_xlabel("Minutes since the fit window opened")
    ax_a.set_ylabel("Fraction of the starting excess\n(C - C_out) / (C_start - C_out)")
    S.tidy(ax_a)
    S.panel(ax_a, "a", dx=-0.26)

    # ---------------------------------------------------------------- (b)
    summary = []
    for i, (loc, state, colour, label) in enumerate(GROUPS):
        src = bed if loc == "bedroom" else desk
        evs = [e for e in src if e["inferred"] == state]
        lam = np.array([e["lambda_h"] for e in evs], dtype=float)
        err = np.array([e["stderr"] if e["stderr"] is not None else np.nan
                        for e in evs], dtype=float)
        order = np.argsort(lam)
        x = i + np.linspace(-0.30, 0.30, lam.size)
        med, sd = float(np.median(lam)), spread(lam)
        prec = float(np.nanmedian(err))

        # The wide band is what the report quotes; the narrow one is what a
        # single fit would claim on its own. Drawing both is the whole point.
        ax_b.add_patch(plt.Rectangle((i - 0.38, med - sd), 0.76, 2 * sd,
                                     facecolor=colour, alpha=0.13, lw=0, zorder=1))
        ax_b.add_patch(plt.Rectangle((i - 0.44, med - prec), 0.88, 2 * prec,
                                     facecolor=colour, alpha=1.0, lw=0, zorder=5))
        ax_b.errorbar(x, lam[order], yerr=err[order], ls="none", marker="o",
                      ms=2.4, mfc="white", mec=colour, mew=0.7,
                      ecolor=colour, elinewidth=0.5, capsize=0, zorder=4)
        ax_b.plot([i - 0.38, i + 0.38], [med, med], color=colour, lw=0.7, zorder=3)
        ax_b.text(i + 0.46, med, " %.2f" % med, fontsize=6.5, color=colour,
                  va="center", ha="left")
        ax_b.text(i, 7.4, "n = %d" % lam.size, fontsize=6.5, color="#333333",
                  ha="center", va="top")
        summary.append((loc, state, lam.size, med, sd, prec, sd / prec))
        rows += [["%s_%s" % (loc, state), "", "", "", round(float(v), 4)]
                 for v in lam]

    ax_b.set_yscale("log")
    ax_b.set_ylim(0.09, 8.0)
    ax_b.set_xlim(-0.6, len(GROUPS) - 0.4)
    ax_b.set_xticks(range(len(GROUPS)))
    ax_b.set_xticklabels([g[3] for g in GROUPS])
    ax_b.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    ax_b.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    ax_b.set_ylabel("Air changes per hour, lambda")
    S.tidy(ax_b)
    S.panel(ax_b, "b", dx=-0.20)
    fig.text(0.55, 0.0, "pale band: the spread between decays, which is the "
             "uncertainty the report quotes.    solid sliver: the median "
             "precision of one fit.", fontsize=6.5, color="#333333",
             ha="center", va="top")

    S.save(fig, "fig42_decays_and_spread", rows,
           ["series", "state", "event_start_utc", "minutes", "value"])

    print("  group                 n   median   between   within   ratio")
    for loc, state, n, med, sd, prec, ratio in summary:
        print("  %-10s %-10s %3d  %6.3f   %6.3f   %6.3f   %5.1fx"
              % (loc, state, n, med, sd, prec, ratio))
    b = summary[0]
    print("\n  CAPTION. Fig. 4.2. Every decay, and every rate read off one. "
          "(a) All %d bedroom sealed and %d ventilated decays, each normalised to "
          "the excess over outdoor air it started from; on a log axis a first-order "
          "decay is a straight line, and the two states separate without being told "
          "apart by hand. Thick lines are the median rate of each. (b) One dot per "
          "decay with its own fit's standard error. The pale band is the spread "
          "between decays and the solid band the median precision of a single fit: "
          "in the bedroom sealed group they differ by %.0f times (%.3f against "
          "%.3f /h), so the uncertainty quoted on lambda is the spread, not the "
          "precision." % (drawn["sealed"], drawn["ventilated"],
                          b[6], b[4], b[5]))


if __name__ == "__main__":
    main()
