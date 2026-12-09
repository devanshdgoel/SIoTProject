"""
fig32_departure_to_rate.py   ->  Fig. 3.2

MESSAGE. One real departure goes from raw readings to a fitted decay and a rate,
and on a log scale that fit is a straight line.

SELECTION RULE. Of the bedroom sealed decays anchored on a departure, those the
fitter resolved (r2 >= 0.95), take the one whose lambda is closest to the median
of every bedroom sealed decay. Nothing is hand picked: the rule is applied in
code below and the chosen event is printed. The r2 gate drops 2 of 13 departure
decays; it is there because this figure's job is to show what the method does
when it works, and Fig. 4.2 shows the spread over every event.

Panels
  (a) raw 1-minute CO2, the despiked 5-minute series, the 25-minute median
      filter the detector runs on, the fit window and the fitted curve.
  (b) the same decay as ln(C - C_inf) against time, with the free-asymptote fit
      and the forced-to-C_out fit, so the reader can see what forcing costs.
  (c) residuals of the served fit, in ppm.

Run:  python figures/fig32_departure_to_rate.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis import features                     # noqa: E402
from storage.database import Database             # noqa: E402
import _style as S                                # noqa: E402

ROOM = "bedroom"
MIN_R2 = 0.95


def pick(db):
    """The sealed departure-anchored decay closest to the room's median rate."""
    with db.conn() as c:
        rows = [dict(r) for r in c.execute(
            "SELECT start_ts, end_ts, lambda_h, stderr, r2, c_out, c_inf, method, "
            "inferred FROM decay_events WHERE location=? AND inferred='sealed' "
            "AND lambda_h IS NOT NULL", (ROOM,)).fetchall()]
    if not rows:
        raise SystemExit("no sealed decays for " + ROOM)
    med = float(np.median([r["lambda_h"] for r in rows]))
    deps = [r for r in rows if (r["method"] or "").startswith("departure")] or rows
    resolved = [r for r in deps if (r["r2"] or 0.0) >= MIN_R2] or deps
    best = min(resolved, key=lambda r: abs(r["lambda_h"] - med))
    print("  %d departure-anchored, %d of them with r2 >= %.2f"
          % (len(deps), len(resolved), MIN_R2))
    print("  room median lambda %.3f /h over %d sealed decays" % (med, len(rows)))
    print("  chosen event %s  lambda %.3f /h  r2 %.3f  method %s"
          % (pd.Timestamp(best["start_ts"], unit="s", tz="UTC"),
             best["lambda_h"], best["r2"] or 0.0, best["method"]))
    return best, med, len(rows), len(resolved)


def main():
    S.use()
    db = Database("data/siot.db")
    ev, med, n_sealed, n_res = pick(db)

    t0 = pd.Timestamp(ev["start_ts"], unit="s", tz="UTC")
    t1 = pd.Timestamp(ev["end_ts"], unit="s", tz="UTC")
    # The departure is the fit window's start less the standard 20 minute offset.
    dep = t0 - pd.Timedelta(minutes=features.DEPARTURE_OFFSET_MIN)
    lo, hi = dep - pd.Timedelta(hours=2), dep + pd.Timedelta(hours=3)

    raw = features.series(db, "co2_ppm", ROOM, int(lo.timestamp()),
                          int(hi.timestamp()), step=60)
    grid = features.series(db, "co2_ppm", ROOM, int(lo.timestamp()),
                           int(hi.timestamp()))
    clean, _ = features.despike(grid)
    # The detector votes on a 25 minute median: 5 samples of the 5 minute grid.
    smooth = clean.rolling(5, center=True, min_periods=2).median()

    seg = clean.loc[t0:t1].dropna()
    c_out = float(ev["c_out"])
    c_inf = float(ev["c_inf"]) if ev["c_inf"] is not None else c_out
    hours = (seg.index - seg.index[0]).total_seconds().to_numpy() / 3600.0

    # Refit both ways here rather than trusting the stored row, so the two lines
    # drawn in (b) are the two models actually compared, on these samples.
    forced = features.fit_decay(seg, c_out)
    free = features.fit_decay_free(seg, c_out)
    y = seg.to_numpy(dtype=float)

    def amplitude(lam, asym):
        """The least-squares scale of exp(-lambda t) on (C - asymptote).

        Neither fitter returns the amplitude, only the rate and the asymptote,
        so it is recovered here rather than read off the first sample, which
        would hand one noisy reading the whole curve.
        """
        e = np.exp(-lam * hours)
        return float(np.sum((y - asym) * e) / np.sum(e ** 2))

    lam_forced = forced["lambda_h"] if forced else ev["lambda_h"]
    a_forced = amplitude(lam_forced, c_out)
    lam_free, inf_free = ((free["lambda_h"], free["c_inf"]) if free
                          else (lam_forced, c_out))
    a_free = amplitude(lam_free, inf_free)
    print("  served, forced to C_out %.0f: lambda %.3f /h" % (c_out, lam_forced))
    print("  free asymptote:           lambda %.3f /h at C_inf %.0f ppm"
          % (lam_free, inf_free))

    # The pipeline serves the forced fit, so that is the curve drawn and the
    # residuals shown; the free fit is the alternative, drawn for comparison.
    served = c_out + a_forced * np.exp(-lam_forced * hours)
    other = inf_free + a_free * np.exp(-lam_free * hours)
    resid = y - served

    fig = plt.figure(figsize=(S.FULL_W, 4.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.62, wspace=0.26)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # ---------------------------------------------------------------- (a)
    ax_a.plot(raw.index, raw.to_numpy(), color=S.REJECTED, lw=0.0, marker=".",
              ms=1.3, zorder=2, label="raw 1 min")
    ax_a.plot(clean.index, clean.to_numpy(), color=S.MEASURED, lw=0.9, zorder=3)
    ax_a.plot(smooth.index, smooth.to_numpy(), color=S.SEALED, lw=0.8, ls="-",
              alpha=0.85, zorder=3)
    ax_a.axvspan(t0, t1, color=S.MODEL, alpha=0.10, lw=0, zorder=1)
    ax_a.plot(seg.index, served, color=S.MODEL, lw=1.3, zorder=5)
    ax_a.axhline(c_out, color=S.THRESHOLD, lw=0.5, ls=":", zorder=1)
    ax_a.axvline(dep, color=S.ERROR, lw=0.7, zorder=4)

    ax_a.annotate("C_out %.0f" % c_out, xy=(hi, c_out), fontsize=6,
                  color=S.THRESHOLD, va="center", ha="left",
                  xytext=(2, 0), textcoords="offset points", annotation_clip=False)
    ymax = float(np.nanmax(raw.to_numpy()))
    ymin = min(float(np.nanmin(raw.to_numpy())), c_out)
    span = ymax - ymin
    ax_a.set_ylim(ymin - 0.06 * span, ymax + 0.34 * span)
    S.note(ax_a, "departure detected: 4 of 6 samples\nfalling faster than -40 ppm/h",
           xy=(dep, ymax),
           xytext=(dep - pd.Timedelta(minutes=100), ymax + 0.20 * span),
           color=S.ERROR)
    S.note(ax_a, "fit window: 60 min,\nstarting 20 min later",
           xy=(t0 + (t1 - t0) / 2, float(seg.max())),
           xytext=(t1 + pd.Timedelta(minutes=12), ymax + 0.21 * span),
           color=S.MODEL)

    ax_a.set_ylabel("CO2 (ppm)")
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax_a.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax_a.set_xlim(lo, hi)
    ax_a.set_xlabel("Time on %s (UTC)" % dep.strftime("%d %b"))
    S.tidy(ax_a)
    S.panel(ax_a, "a", dx=-0.055)
    S.n_label(ax_a, "grey raw 1 min    black despiked 5 min    blue 25 min median",
              "lower left")

    # ---------------------------------------------------------------- (b)
    # Drawn against the asymptote the system actually uses, outdoor air, so the
    # served fit is the straight line and the free fit is the curve beside it.
    mins = hours * 60.0
    ax_b.plot(mins, np.log(y - c_out), ls="none", marker="o", ms=2.2,
              mfc="white", mec=S.MEASURED, mew=0.6, zorder=3)
    ax_b.plot(mins, np.log(a_forced) - lam_forced * hours, color=S.MODEL,
              lw=1.3, zorder=4)
    if free:
        ax_b.plot(mins, np.log(np.clip(other - c_out, 1e-3, None)),
                  color=S.BASELINE, lw=1.0, ls="--", zorder=3)
        ax_b.text(0.97, 0.88, "free asymptote (%.0f ppm):  -%.3f /h"
                  % (inf_free, lam_free), transform=ax_b.transAxes,
                  fontsize=6.5, color=S.BASELINE, va="top", ha="right")
    ax_b.text(0.97, 0.97, "served, forced to C_out:  -%.3f /h" % lam_forced,
              transform=ax_b.transAxes, fontsize=6.5, color=S.MODEL,
              va="top", ha="right")
    ax_b.set_xlabel("Time since departure (min)")
    ax_b.set_ylabel("ln(C - C_out)")
    S.tidy(ax_b)
    S.panel(ax_b, "b", dx=-0.17)
    S.n_label(ax_b, "r2 = %.3f" % (forced["r2"] if forced else (ev["r2"] or 0.0)),
              "lower left")

    # ---------------------------------------------------------------- (c)
    ax_c.axhline(0.0, color=S.BASELINE, lw=0.7, zorder=2)
    ax_c.plot(mins, resid, ls="none", marker="o", ms=2.2, mfc="white",
              mec=S.MEASURED, mew=0.6, zorder=3)
    lim = max(30.0, float(np.nanmax(np.abs(resid))) * 1.25)
    ax_c.set_ylim(-lim, lim)
    ax_c.set_xlabel("Time since departure (min)")
    ax_c.set_ylabel("Residual (ppm)")
    S.tidy(ax_c)
    S.panel(ax_c, "c", dx=-0.17)
    S.n_label(ax_c, "RMS %.1f ppm of a %.0f ppm fall"
              % (float(np.sqrt(np.mean(resid ** 2))),
                 float(seg.iloc[0] - seg.iloc[-1])), "upper right")

    rows = [[dep.strftime("%Y-%m-%d %H:%M"), round(m, 2), round(v, 1),
             round(s, 1), round(o, 1), round(r, 2)]
            for m, v, s, o, r in zip(mins, y, served, other, resid)]
    S.save(fig, "fig32_departure_to_rate", rows,
           ["departure_utc", "minutes_since_departure", "co2_ppm",
            "served_fit_ppm", "free_asymptote_fit_ppm", "residual_ppm"])

    print("\n  CAPTION. Fig. 3.2. One bedroom departure, from raw readings to a "
          "ventilation rate. (a) Raw 1 min CO2, the despiked 5 min series and the "
          "25 min median the detector votes on, with the 60 min fit window and the "
          "served fit. (b) Against outdoor air the decay is a straight line of "
          "slope -lambda = -%.3f /h; letting the asymptote float instead gives "
          "%.3f /h at %.0f ppm, which 60 min of data cannot distinguish, and is "
          "why the asymptote is held at outdoor air. (c) Residuals, RMS %.1f ppm. "
          "n = 1 event: of the %d bedroom departure decays the fitter resolved, "
          "the one closest to the median of all %d sealed decays, %.3f /h."
          % (lam_forced, lam_free, inf_free,
             float(np.sqrt(np.mean(resid ** 2))), n_res, n_sealed, med))


if __name__ == "__main__":
    main()
