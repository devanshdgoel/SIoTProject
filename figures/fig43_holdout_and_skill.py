"""
fig43_holdout_and_skill.py   ->  Fig. 4.3

MESSAGE. Given only what was known before a night happened, the model tracks it,
it beats "the room stays where it is" on nearly every night, and the parameters
the room taught it beat the published defaults.

SELECTION RULE for panel (a): the night whose skill is the median of every scored
night. Applied in code and printed. Panels (b) and (c) use every night and every
scored prediction; nothing is excluded by hand.

Panels
  (a) one held-out night: what the sensor recorded, what a model refitted without
      that night predicted from its opening sample, and persistence.
  (b) one dot per night, persistence error against model error, with the line of
      equal error; dots below it are nights the model won.
  (c) forecast skill of the learned parameters against the published defaults,
      at 30 min and 2 h, from the predictions the running system logged.

Run:  python figures/fig43_holdout_and_skill.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis import features, holdout                      # noqa: E402
from analysis.ventilation import STEP_MIN, trajectory       # noqa: E402
from storage.database import Database                       # noqa: E402
import _style as S                                          # noqa: E402

ROOM = "bedroom"
# The whole record. The validation's own default is 21 days, which here would
# throw away a third of the nights for no reason other than the default.
DAYS = 45


def replay(db, night, now, days=DAYS):
    """Re-run the chosen night so the three curves can be drawn.

    one_night_out scores the nights and keeps the numbers, not the series, so
    the night is replayed here with the same c_out and the same lambda and
    source it was scored with - read back off the night's own record, not
    refitted, so the drawn line is the line that was scored.
    """
    now = int(now)
    start = now - days * 86400
    co2, _ = features.despike(features.series(db, "co2_ppm", ROOM, start, now))
    labels = db.labels(location=ROOM, start=start, end=now)
    for a, b, day in features.night_windows(db, start, now):
        if day != night["day"]:
            continue
        seg = co2.loc[pd.Timestamp(a, unit="s", tz="UTC"):
                      pd.Timestamp(b, unit="s", tz="UTC")].dropna()
        minutes = int(round((seg.index[-1] - seg.index[0]).total_seconds() / 60.0))
        source = night["source_used"] * night["people"]
        steps = trajectory(float(seg.iloc[0]), minutes, night["lambda_used"],
                           source, c_out, occupied=True)
        every = max(1, int(STEP_MIN * 60 / features.GRID_S))
        stamps = [int(t.timestamp()) for t in seg.index][::every][1:]
        keep = [i for i, ts in enumerate(stamps)
                if features.label_at(labels, ts, "window") != "open"]
        idx = seg.index[::every][1:]
        return seg, idx, [c for _m, c in steps], keep
    raise SystemExit("could not replay " + night["day"])


def main():
    S.use()
    db = Database("data/siot.db")

    global c_out
    # Pinned to the last reading in the database rather than the wall clock, so
    # re-running the script on a different afternoon redraws the same figure
    # from the same data instead of quietly sliding its window.
    with db.conn() as c:
        cutoff = int(c.execute(
            "SELECT MAX(ts) FROM observations WHERE metric='co2_ppm' AND location=?",
            (ROOM,)).fetchone()[0])
    print("  data cut-off %s"
          % pd.Timestamp(cutoff, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M UTC"))
    rep = holdout.one_night_out(db, ROOM, days=DAYS, now=cutoff)
    nights = rep["nights"]
    c_out = rep["c_out"]
    summary = rep["summary"]
    skills = np.array([n["skill"] for n in nights], dtype=float)
    pick = nights[int(np.argsort(skills)[len(skills) // 2])]
    print("  %d nights scored, %d skipped; median skill %+.0f%%"
          % (len(nights), len(rep["skipped"]), 100 * summary["median_skill"]))
    print("  panel (a) night %s: skill %+.0f%%, lambda %.3f /h, source %.0f ppm/h"
          % (pick["day"], 100 * pick["skill"], pick["lambda_used"],
             pick["source_used"]))

    fig = plt.figure(figsize=(S.FULL_W, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.42)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))
    rows = []

    # ---------------------------------------------------------------- (a)
    seg, idx, pred, keep = replay(db, pick, cutoff)
    hrs = (seg.index - seg.index[0]).total_seconds().to_numpy() / 3600.0
    phrs = (idx - seg.index[0]).total_seconds().to_numpy() / 3600.0
    n = min(len(phrs), len(pred))
    ax_a.plot(hrs, seg.to_numpy(dtype=float), color=S.MEASURED, lw=1.0, zorder=4)
    ax_a.plot(phrs[:n], pred[:n], color=S.MODEL, lw=1.3, zorder=3)
    ax_a.axhline(float(seg.iloc[0]), color=S.BASELINE, lw=1.0, ls="--", zorder=2)
    ax_a.text(hrs[-1], float(seg.iloc[0]), " persistence", fontsize=6.5,
              color=S.BASELINE, va="bottom", ha="right")
    ax_a.text(phrs[n - 1], pred[n - 1], " model", fontsize=6.5, color=S.MODEL,
              va="center", ha="left")
    k = int(len(hrs) * 0.72)
    ax_a.text(float(hrs[k]), float(seg.iloc[k]), "measured ", fontsize=6.5,
              color=S.MEASURED, va="top", ha="right")
    # The last stretch of many nights is the morning airing. A model told nothing
    # about an opening is not marked against one, so say where scoring stopped.
    drop = float(seg.iloc[-2] - seg.iloc[-1]) if seg.size > 2 else 0.0
    if drop > 300:
        S.note(ax_a, "morning airing", xy=(float(hrs[-1]), float(seg.iloc[-1])),
               xytext=(float(hrs[-1]) * 0.60, float(seg.iloc[-1])),
               color=S.VENTILATED, ha="left")
    if keep and max(keep) + 1 < len(phrs):
        cut = float(phrs[max(keep)])
        ax_a.axvspan(cut, float(hrs[-1]), color=S.VENTILATED, alpha=0.13,
                     lw=0, zorder=1)
        ax_a.text(float(hrs[-1]), ax_a.get_ylim()[0], " window open,\n not scored ",
                  fontsize=6, color=S.VENTILATED, ha="right", va="bottom")
    ax_a.set_xlabel("Hours into the night")
    ax_a.set_ylabel("CO2 (ppm)")
    ax_a.set_xlim(0, max(hrs[-1], phrs[n - 1]) * 1.02)
    S.tidy(ax_a)
    S.panel(ax_a, "a", dx=-0.23)
    S.n_label(ax_a, "%s   skill %+.0f%%" % (pick["day"], 100 * pick["skill"]),
              "upper left")
    rows += [["night_%s" % pick["day"], round(float(h), 3),
              round(float(v), 1), ""]
             for h, v in zip(hrs, seg.to_numpy(dtype=float))]
    rows += [["night_%s_model" % pick["day"], round(float(h), 3), "",
              round(float(p), 1)] for h, p in zip(phrs[:n], pred[:n])]

    # ---------------------------------------------------------------- (b)
    mae = np.array([x["mae_ppm"] for x in nights], dtype=float)
    naive = np.array([x["naive_mae_ppm"] for x in nights], dtype=float)
    won = int(np.sum(mae < naive))
    hi = float(max(mae.max(), naive.max())) * 1.15
    ax_b.plot([0, hi], [0, hi], color=S.BASELINE, lw=0.8, ls="--", zorder=2)
    ax_b.plot(naive[mae < naive], mae[mae < naive], ls="none", marker="o",
              ms=3.0, mfc="white", mec=S.MODEL, mew=0.8, zorder=4)
    ax_b.plot(naive[mae >= naive], mae[mae >= naive], ls="none", marker="o",
              ms=3.0, mfc="white", mec=S.ERROR, mew=0.8, zorder=4)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(40, hi)
    ax_b.set_ylim(40, hi)
    ax_b.set_xlabel("Persistence error (ppm)")
    ax_b.set_ylabel("Model error (ppm)")
    ax_b.text(0.97, 0.20, "model wins below the line", transform=ax_b.transAxes,
              fontsize=6.5, color=S.MODEL, ha="right", va="bottom")
    S.tidy(ax_b)
    S.panel(ax_b, "b", dx=-0.30)
    S.n_label(ax_b, "%d of %d nights" % (won, len(nights)), "lower left")
    rows += [["holdout_night", x["day"], x["naive_mae_ppm"], x["mae_ppm"]]
             for x in nights]

    # ---------------------------------------------------------------- (c)
    sk = [r for r in db.forecast_skill(location=ROOM, days=3650)
          if r["skill"] is not None]
    horizons = sorted({r["horizon_s"] for r in sk})
    width, bases, allv = 0.34, ("default", "learned"), []
    for j, basis in enumerate(bases):
        vals, ns = [], []
        for h in horizons:
            row = next((r for r in sk if r["horizon_s"] == h
                        and r["basis"] == basis), None)
            vals.append(0.0 if row is None else 100.0 * row["skill"])
            ns.append(0 if row is None else row["n"])
        x = np.arange(len(horizons)) + (j - 0.5) * width
        colour = S.BASELINE if basis == "default" else S.MODEL
        ax_c.bar(x, vals, width * 0.92, color=colour, zorder=3)
        allv.extend(vals)
        for k, (xi, v, nn) in enumerate(zip(x, vals, ns)):
            ax_c.text(xi, v + (3 if v >= 0 else -3), "%+.0f%%" % v, fontsize=6.5,
                      color=colour, ha="center",
                      va="bottom" if v >= 0 else "top")
            ax_c.text(xi, 0, " n=%d " % nn, fontsize=6, color="#333333",
                      ha="center", va="bottom" if v < 0 else "top", rotation=90)
            rows.append(["forecast_skill_%s" % basis,
                         "%d s" % horizons[k], nn, round(v, 1)])
    ax_c.axhline(0, color=S.MEASURED, lw=0.6, zorder=4)
    ax_c.set_xticks(range(len(horizons)))
    ax_c.set_xticklabels(["%g min" % (h / 60) if h < 3600 else "%g h" % (h / 3600)
                          for h in horizons])
    ax_c.set_ylabel("Skill against persistence (%)")
    span = max(allv) - min(allv)
    ax_c.set_ylim(min(allv) - 0.16 * span, max(allv) + 0.34 * span)
    ax_c.text(0.5, 0.99, "grey: published defaults\ngreen: learned here",
              transform=ax_c.transAxes, fontsize=6.5, color="#333333",
              ha="center", va="top")
    S.tidy(ax_c)
    S.panel(ax_c, "c", dx=-0.30)

    S.save(fig, "fig43_holdout_and_skill", rows,
           ["series", "x", "persistence_or_n", "model_or_value"])

    print("\n  CAPTION. Fig. 4.3. The model against nights it never saw. (a) %s, the "
          "night whose skill is the median of all %d: measured CO2, the trajectory "
          "predicted from the opening sample by a model refitted without this night, "
          "and persistence. (b) Every night, persistence error against model error; "
          "the model is closer on %d of %d. (c) Forecast skill of the logged "
          "predictions, learned parameters against the published defaults. Median "
          "skill over the %d nights is %+.0f%%, typical error %.0f ppm."
          % (pick["day"], len(nights), won, len(nights), len(nights),
             100 * summary["median_skill"], summary["median_mae_ppm"]))


if __name__ == "__main__":
    main()
