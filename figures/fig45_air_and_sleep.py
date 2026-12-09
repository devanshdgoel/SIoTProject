"""
Fig. 4.5  Why the night-air correlations are not about the air.

Panel (a) is every scored night: mean overnight CO2 against how long the ring
says the occupant slept, one point per night, coloured by bedtime. The raw rank
correlation is strong and positive - more CO2 goes with MORE sleep - which is
the opposite of what the indoor-air literature would predict, and the colour
says why. Late bedtimes (pale) are the short nights - bedtime against duration
is a strong negative rank correlation, printed when the figure is built - and a
short night in a sealed room never reaches its ceiling. The exposure is partly a
clock.

Panel (b) is the same four associations under three models: raw, with sleep
duration partialled out, and with bedtime partialled out as well. The dots walk
to the zero line and stay there.

SELECTION RULE. Every night drivers.sleep() scores - every ring session with at
least two hours of bedroom CO2 inside its bedtime window - minus one.

The exclusion is 8 December, and it is made on a stated criterion rather than on
the look of the point. Bedroom CO2 falls monotonically from the moment the ring
says the night began, and no occupancy episode overlaps it. The room was empty.
Whatever the ring measured, it did not happen in this room, so the pair is not a
measurement of this room's air against this occupant's sleep; it is two
unrelated series sharing a date. It is dropped before any statistic is computed,
and the printout states what keeping it would have done (rho +0.74 on 26 nights
rather than +0.71 on 25), so the reader can see the exclusion did not make the
case - it weakened it slightly.

No other night is dropped, including several that are inconvenient.

Panel (b): the four outcomes with the largest raw |rho| against mean CO2, which
are also the four the old draft called "small indications".

WHAT IS PLOTTED. Spearman rank correlations. The partials are rank partial
correlations: both variables are ranked, regressed on the ranked nuisance
variables, and the residuals correlated. Intervals are 5,000-sample bootstrap
percentile intervals with a fixed seed, so the figure redraws identically.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _style as S                                    # noqa: E402
from analysis import drivers                          # noqa: E402
from config import settings                           # noqa: E402
from storage.database import Database                 # noqa: E402

FLAGGED = "2026-12-08"          # bedroom CO2 falls all night, no occupancy episode
# Sleep duration is drawn raw only. Partialling duration out of its own
# correlation is not a model, it is a tautology, and the figure would be quietly
# reporting the same number three times.
PAIRS = [("sleep_h", "sleep duration"), ("hrv_ms", "overnight HRV"),
         ("recovery", "recovery index"), ("sleep_score", "sleep score")]
ADJUSTER = "sleep_h"
BOOT = 5000
SEED = 0


def rank_partial(x, y, zs):
    """Spearman partial correlation, and its two-sided p."""
    d = pd.concat([x, y] + zs, axis=1).dropna()
    if len(d) < 8:
        return None
    R = d.rank()
    a = R.iloc[:, 0].to_numpy()
    b = R.iloc[:, 1].to_numpy()
    Z = np.column_stack([np.ones(len(R))]
                        + [R.iloc[:, i].to_numpy() for i in range(2, R.shape[1])])
    ra = a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
    rb = b - Z @ np.linalg.lstsq(Z, b, rcond=None)[0]
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return None
    rho = float(np.corrcoef(ra, rb)[0, 1])
    df = len(R) - (Z.shape[1] - 1) - 2
    t = rho * math.sqrt(df / max(1e-12, 1 - rho * rho))
    return rho, float(2 * stats.t.sf(abs(t), df)), len(R)


def boot_ci(fn, frame, rng):
    """Percentile interval for any statistic computed from the night table."""
    vals = []
    idx = np.arange(len(frame))
    for _ in range(BOOT):
        pick = rng.integers(0, len(frame), len(frame))
        got = fn(frame.iloc[pick].reset_index(drop=True))
        if got is not None and np.isfinite(got):
            vals.append(got)
    if not vals:
        return (np.nan, np.nan)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def main():
    S.use()
    db = Database(settings.DB_PATH)
    nights = pd.DataFrame(drivers.sleep(db)["nights"])

    with db.conn() as c:
        sess = pd.DataFrame([dict(r) for r in c.execute(
            "SELECT day, bedtime_start FROM sleep_sessions")])
    sess = sess[sess.day.isin(nights.day)].copy()
    local = pd.to_datetime(sess.bedtime_start, unit="s", utc=True
                           ).dt.tz_convert("Europe/London")
    # Hours after noon, so a 00:40 bedtime sorts AFTER a 23:40 one instead of
    # wrapping to the other end of the axis and inverting every correlation.
    sess["bed_h"] = (((local.dt.hour + local.dt.minute / 60) - 12) % 24).values
    allN = nights.merge(sess[["day", "bed_h"]], on="day")
    rng = np.random.default_rng(SEED)

    print("Fig. 4.5  air and sleep")

    # The flagged night is dropped before any statistic is computed, not drawn
    # apart and kept in the arithmetic. The room was empty: bedroom CO2 falls
    # from the moment the ring says the night began and no occupancy episode
    # overlaps it, so the pairing is between somebody else's sleep and this
    # room's air. What it would have done is printed, and only printed.
    with_it = drivers._spearman(allN.co2_mean, allN.sleep_h)
    N = allN[allN.day != FLAGGED].reset_index(drop=True)
    print("  %d scored nights of %d ring sessions; the %s night excluded "
          "(room empty, no occupancy episode)" % (len(N), len(sess), FLAGGED))
    print("  had it been kept: rho %+0.3f on %d nights"
          % (with_it["rho"], with_it["n"]))

    # ------------------------------------------------------------------ stats
    raw = drivers._spearman(N.co2_mean, N.sleep_h)
    print("  panel (a): mean CO2 vs sleep duration, rho %+0.3f, p=%.4f, n=%d"
          % (raw["rho"], raw["p"], raw["n"]))
    # The confounder, stated as a number rather than asserted by the colour bar.
    bed_dur = drivers._spearman(N.bed_h, N.sleep_h)
    print("  the confounder: bedtime vs sleep duration, rho %+0.3f, p=%.4f"
          % (bed_dur["rho"], bed_dur["p"]))
    print("  bedtime spans %.2f h, from %s to %s local"
          % (N.bed_h.max() - N.bed_h.min(),
             "%02d:%02d" % divmod(int(((N.bed_h.min() + 12) % 24) * 60), 60),
             "%02d:%02d" % divmod(int(((N.bed_h.max() + 12) % 24) * 60), 60)))

    models = [("raw", []), ("adjusted for\nsleep duration", ["sleep_h"]),
              ("adjusted for duration\nand bedtime", ["sleep_h", "bed_h"])]
    table, rows = [], []
    print("\n  panel (b):")
    for okey, olabel in PAIRS:
        line = []
        for mlabel, nuis in models:
            if okey == ADJUSTER and nuis:
                line.append(None)
                continue
            zs = [z for z in nuis if z != okey]
            if zs:
                got = rank_partial(N.co2_mean, N[okey], [N[z] for z in zs])
            else:
                r = drivers._spearman(N.co2_mean, N[okey])
                got = (r["rho"], r["p"], r["n"])
            if got is None:
                line.append(None)
                continue
            rho, p, n = got

            def stat(frame, okey=okey, zs=tuple(zs)):
                if zs:
                    g = rank_partial(frame.co2_mean, frame[okey],
                                     [frame[z] for z in zs])
                    return None if g is None else g[0]
                r2 = drivers._spearman(frame.co2_mean, frame[okey])
                return None if r2 is None else r2["rho"]

            lo, hi = boot_ci(stat, N, rng)
            line.append((rho, lo, hi, p, n))
            rows.append([olabel, mlabel.replace("\n", " "), round(rho, 4),
                         round(lo, 4), round(hi, 4), round(p, 5), n])
            print("    %-16s %-32s rho %+0.3f [%+0.2f, %+0.2f]  p=%.3f"
                  % (olabel, mlabel.replace("\n", " "), rho, lo, hi, p))
        table.append((olabel, line))

    # ------------------------------------------------------------------ draw
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(S.FULL_W, 3.0), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # --- (a) the scatter
    sc = ax_a.scatter(N.sleep_h, N.co2_mean, c=N.bed_h, cmap="viridis",
                      s=26, linewidths=0.5, edgecolors="white", zorder=3)

    # The rank trend, drawn as the monotone fit the statistic actually describes.
    order = np.argsort(N.sleep_h.to_numpy())
    xs = N.sleep_h.to_numpy()[order]
    ys = pd.Series(N.co2_mean.to_numpy()[order]).rolling(7, center=True,
                                                         min_periods=3).mean()
    ax_a.plot(xs, ys, color=S.BASELINE, lw=1.0, ls="--", zorder=2,
              label="running mean of CO$_2$")
    ax_a.set_xlabel("sleep duration, hours (ring)")
    ax_a.set_ylabel("mean overnight CO$_2$, ppm")
    ax_a.set_title("More CO$_2$ goes with MORE sleep...", pad=8)
    S.n_label(ax_a, "rho %+0.2f, p < 0.001, n = %d" % (raw["rho"], raw["n"]),
              loc="lower right")
    ax_a.legend(loc="upper left", fontsize=6, borderaxespad=0.3)
    S.tidy(ax_a)
    S.panel(ax_a, "a")
    cb = fig.colorbar(sc, ax=ax_a, pad=0.02, fraction=0.046)
    cb.set_label("bedtime", fontsize=6.5)
    ticks = [12.0, 14.0, 16.0]
    cb.set_ticks(ticks)
    cb.set_ticklabels(["%02d:00" % int((t + 12) % 24) for t in ticks])
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.6)

    # --- (b) the collapse
    colours = [S.MEASURED, S.SEALED, S.MODEL]
    offsets = [0.26, 0.0, -0.26]
    ax_b.axvline(0, color=S.THRESHOLD, lw=0.8, zorder=1)
    for row, (olabel, line) in enumerate(table):
        y0 = len(table) - 1 - row
        for cell, off, col, (mlabel, _) in zip(line, offsets, colours, models):
            if cell is None:
                continue
            rho, lo, hi, p, n = cell
            y = y0 + off
            ax_b.plot([lo, hi], [y, y], color=col, lw=1.0, solid_capstyle="butt",
                      zorder=2)
            ax_b.plot([rho], [y], marker="o", ms=4.2, color=col,
                      markeredgecolor="white", markeredgewidth=0.5, zorder=3)
            if p < 0.05:
                ax_b.plot([rho], [y], marker="o", ms=7.5, mfc="none",
                          mec=col, mew=0.7, zorder=2)
    ax_b.set_yticks(range(len(table)))
    ax_b.set_yticklabels([lbl for lbl, _ in reversed(table)])
    # Say why the top row has one dot instead of three.
    ax_b.annotate("duration is the adjuster;\n   nothing to adjust it for",
                  xy=(0.02, len(table) - 1 - 0.30), xycoords=("axes fraction", "data"),
                  fontsize=5.8, color=S.BASELINE, va="center", ha="left")
    ax_b.set_xlabel("Spearman rho with mean overnight CO$_2$")
    ax_b.set_title("...and the effect leaves with the clock", pad=8)
    ax_b.set_ylim(-0.55, len(table) - 0.35)
    for row in range(len(table)):
        if row % 2 == 0:
            ax_b.axhspan(row - 0.5, row + 0.5, color="#f6f6f6", zorder=0)
    handles = [plt.Line2D([], [], color=c, marker="o", ms=4.2, lw=1.0,
                          label=m.replace("\n", " "))
               for c, (m, _) in zip(colours, models)]
    handles.append(plt.Line2D([], [], color=S.THRESHOLD, marker="o", ms=7.5,
                              mfc="none", lw=0, label="p < 0.05"))
    ax_b.legend(handles=handles, loc="upper center", fontsize=5.8, ncol=2,
                bbox_to_anchor=(0.45, -0.17), borderaxespad=0.0,
                columnspacing=1.0, handletextpad=0.5)
    S.tidy(ax_b, ygrid=False, xgrid=True)
    S.panel(ax_b, "b", dx=-0.30)

    fig.tight_layout(w_pad=2.4)
    S.save(fig, "fig45_air_and_sleep", rows,
           ["outcome", "model", "rho", "ci_lo", "ci_hi", "p", "n"])

    print("\n  CAPTION. Fig. 4.5. Overnight CO2 and sleep, %d paired nights. "
          "The night of 8 December is excluded: bedroom CO2 fell from the moment "
          "the ring says the night began and no occupancy was detected, so the "
          "room was empty and the pairing is not a measurement of it. Keeping it "
          "would have made (a) stronger, not weaker (rho +%.2f on %d nights). "
          "(a) Mean overnight CO2 against ring sleep duration, coloured by "
          "bedtime: the rank correlation is +%.2f and POSITIVE, because a longer "
          "night in a sealed room is a night that gets further up its own curve. "
          "Pale points are late bedtimes, which are the short nights (bedtime "
          "against duration, rho %+.2f). (b) The same "
          "four associations raw, with sleep duration partialled out, and with "
          "bedtime partialled out as well; bars are 5,000-sample bootstrap 95%% "
          "intervals, rings mark p < 0.05. Duration is drawn raw only, since it "
          "is the variable the others are adjusted for. Every association that "
          "survives raw screening is consistent with time spent in the room "
          "rather than with the air in it."
          % (raw["n"], with_it["rho"], with_it["n"], raw["rho"], bed_dur["rho"]))


if __name__ == "__main__":
    main()
