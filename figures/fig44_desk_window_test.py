"""
fig44_desk_window_test.py   ->  Fig. 4.4

MESSAGE. The pet made a quantitative promise - how long to clear, and what it
would cost in degrees - a human acted on it, and both halves of the promise can
be checked against what the room then did.

WHAT IS NOT BEING CLAIMED. 976 ppm is not harmful air. The counterfactual line
is labelled "model without window" and nothing else: it is the model's own
forecast of where the room was going, drawn so the advice can be scored, not a
claim about health.

SELECTION RULE. The one live ventilation test in the record: the desk advice of
10 November at 21:38 UTC, which is the only occasion a window-open episode was
detected within half an hour of a "open a window" message. Read from the
display log and the episode table, both quoted in the printout.

Panels
  (a) desk CO2 either side of the advice, with the 800 ppm target, the predicted
      and actual crossing times, the detected window-open period, and the
      model's forecast had the window stayed shut.
  (b) desk temperature over the same span: predicted cost against measured.

Run:  python figures/fig44_desk_window_test.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis import features                           # noqa: E402
from analysis.ventilation import STEP_MIN, trajectory   # noqa: E402
from storage.database import Database                   # noqa: E402
import _style as S                                      # noqa: E402

ROOM = "desk"
ADVICE_TS = 1794346719          # display_log id 506, "open a window 11min -0.3C"
PROMISED_MIN = 11.0
PROMISED_DEG = 0.3
TARGET_PPM = 800.0
# The sealed rate the system was running on when it gave this advice, taken from
# the episode the detector wrote at the time (sealed_lambda_h). The room has been
# refitted since; using today's number would be scoring the advice against a
# model that did not exist yet.
LAMBDA_THEN = 0.806
WINDOW = (1794347100, 1794348600)   # episodes id 61, desk window open
BEFORE_MIN, AFTER_MIN = 45, 95


def main():
    S.use()
    db = Database("data/siot.db")
    c_out = float(dict(db.params(ROOM)["c_out"])["value"])

    t0 = pd.Timestamp(ADVICE_TS, unit="s", tz="UTC")
    lo = ADVICE_TS - BEFORE_MIN * 60
    hi = ADVICE_TS + AFTER_MIN * 60
    co2 = features.series(db, "co2_ppm", ROOM, lo, hi, step=60).dropna()
    tmp = features.series(db, "indoor_temp_c", ROOM, lo, hi, step=60).dropna()

    def near(s, t):
        return float(s.iloc[s.index.get_indexer([t], method="nearest")[0]])

    after = co2.loc[t0:]
    below = after[after < TARGET_PPM]
    crossed = below.index[0]
    cross_min = (crossed - t0).total_seconds() / 60.0
    back = after.loc[crossed:]
    above = back[back >= TARGET_PPM]
    under_min = ((above.index[0] if above.size else back.index[-1])
                 - crossed).total_seconds() / 60.0

    c_at = near(co2, t0)
    t_at = near(tmp, t0)
    t_cross = near(tmp, crossed)
    nadir_t = float(tmp.loc[t0:].min())

    # The source the room was running at, read off the 40 minutes before the
    # advice: whatever was in the room then, the model has to carry it forward.
    pre = co2.loc[t0 - pd.Timedelta(minutes=40):t0]
    slope = float(np.polyfit((pre.index - pre.index[0]).total_seconds().to_numpy()
                             / 3600.0, pre.to_numpy(dtype=float), 1)[0])
    source = slope + LAMBDA_THEN * (c_at - c_out)
    steps = trajectory(c_at, AFTER_MIN, LAMBDA_THEN, source, c_out, occupied=True)
    cf_min = np.array([m for m, _c in steps], dtype=float)
    cf = np.array([c for _m, c in steps], dtype=float)
    cf_at_cross = float(np.interp(cross_min, cf_min, cf))
    cf_end = float(cf[-1])

    print("  advice %s: %.0f ppm, promised %.0f min and -%.1f C"
          % (t0.strftime("%d %b %H:%M UTC"), c_at, PROMISED_MIN, PROMISED_DEG))
    print("  measured: crossed %.0f ppm after %.1f min, %.2f C lost by then, "
          "%.2f C at the coldest" % (TARGET_PPM, cross_min, t_at - t_cross,
                                     t_at - nadir_t))
    print("  stayed under %.0f ppm for %.0f min; nadir %.0f ppm"
          % (TARGET_PPM, under_min, float(after.min())))
    print("  without the window the model had it at %.0f ppm by the crossing "
          "and %.0f ppm after %d min (lambda %.3f /h, source %.0f ppm/h, "
          "ceiling %.0f ppm)"
          % (cf_at_cross, cf_end, AFTER_MIN, LAMBDA_THEN, source,
             c_out + source / LAMBDA_THEN))

    mins = (co2.index - t0).total_seconds().to_numpy() / 60.0
    tmins = (tmp.index - t0).total_seconds().to_numpy() / 60.0
    w0 = (pd.Timestamp(WINDOW[0], unit="s", tz="UTC") - t0).total_seconds() / 60.0
    w1 = (pd.Timestamp(WINDOW[1], unit="s", tz="UTC") - t0).total_seconds() / 60.0

    fig, (ax_a, ax_b) = plt.subplots(
        2, 1, figsize=(S.FULL_W, 3.5), sharex=True,
        gridspec_kw={"height_ratios": [1.6, 1.0], "hspace": 0.18})

    # ---------------------------------------------------------------- (a)
    for ax in (ax_a, ax_b):
        ax.axvspan(w0, w1, color=S.VENTILATED, alpha=0.15, lw=0, zorder=1)
        ax.axvline(0, color=S.ERROR, lw=0.7, zorder=3)
    ax_a.plot(mins, co2.to_numpy(dtype=float), color=S.MEASURED, lw=1.0, zorder=5)
    ax_a.plot(cf_min, cf, color=S.BASELINE, lw=1.1, ls="--", zorder=4)
    ax_a.axhline(TARGET_PPM, color=S.THRESHOLD, lw=0.6, ls=":", zorder=2)
    ax_a.annotate("%d ppm target" % TARGET_PPM, xy=(AFTER_MIN, TARGET_PPM),
                  fontsize=6, color=S.THRESHOLD, va="bottom", ha="right")
    ax_a.text(cf_min[-1], cf_end, "model without window ", fontsize=6.5,
              color=S.BASELINE, va="bottom", ha="right")
    ax_a.text(w0 + (w1 - w0) / 2, ax_a.get_ylim()[1], "window open\n(detected)",
              fontsize=6, color=S.VENTILATED, ha="center", va="top")

    for x, colour, label, dy, ha in (
            (PROMISED_MIN, S.MODEL, "promised %.0f min " % PROMISED_MIN, 22, "right"),
            (cross_min, S.MEASURED, " actual %.1f min" % cross_min, 9, "left")):
        ax_a.plot([x], [TARGET_PPM], marker="v", ms=4.5, color=colour, zorder=6)
        ax_a.annotate(label, xy=(x, TARGET_PPM), xytext=(0, dy),
                      textcoords="offset points", fontsize=6.5, color=colour,
                      ha=ha, va="bottom")
    ax_a.set_ylabel("CO2 (ppm)")
    S.tidy(ax_a)
    S.panel(ax_a, "a", dx=-0.065)
    S.n_label(ax_a, "advice at 0 min: \"open a window 11min -0.3C\"", "upper left")

    # ---------------------------------------------------------------- (b)
    ax_b.plot(tmins, tmp.to_numpy(dtype=float), color=S.MEASURED, lw=1.0, zorder=5)
    ax_b.axhline(t_at, color=S.BASELINE, lw=0.6, ls=":", zorder=2)
    ax_b.axhline(t_at - PROMISED_DEG, color=S.MODEL, lw=0.8, ls="--", zorder=3)
    ax_b.annotate("promised cost, -%.1f C" % PROMISED_DEG,
                  xy=(-BEFORE_MIN + 2, t_at - PROMISED_DEG), fontsize=6.5,
                  color=S.MODEL, va="bottom", ha="left")
    ax_b.plot([cross_min], [t_cross], marker="o", ms=3.4, mfc="white",
              mec=S.MEASURED, mew=0.8, zorder=6)
    ax_b.annotate("-%.2f C by the crossing,\n-%.2f C at the coldest"
                  % (t_at - t_cross, t_at - nadir_t), xy=(cross_min, t_cross),
                  xytext=(cross_min + 6, t_at - 0.12), fontsize=6.5,
                  color=S.MEASURED, va="top", ha="left",
                  arrowprops=dict(arrowstyle="-", lw=0.5, color=S.MEASURED,
                                  shrinkA=0, shrinkB=2))
    ax_b.set_ylabel("Temperature (C)")
    ax_b.set_xlabel("Minutes since the advice appeared")
    ax_b.set_xlim(-BEFORE_MIN, AFTER_MIN)
    S.tidy(ax_b)
    S.panel(ax_b, "b", dx=-0.065)

    rows = [["measured_co2_ppm", round(float(m), 1), round(float(v), 1)]
            for m, v in zip(mins, co2.to_numpy(dtype=float))]
    rows += [["model_without_window_ppm", round(float(m), 1), round(float(v), 1)]
             for m, v in zip(cf_min, cf)]
    rows += [["measured_temp_c", round(float(m), 1), round(float(v), 2)]
             for m, v in zip(tmins, tmp.to_numpy(dtype=float))]
    S.save(fig, "fig44_desk_window_test", rows,
           ["series", "minutes_since_advice", "value"])

    print("\n  CAPTION. Fig. 4.4. One live test of the advice, desk, 10 November "
          "21:38 UTC. At %.0f ppm and rising %.0f ppm/h the pet promised the room "
          "would reach %.0f ppm in %.0f minutes at a cost of %.1f C. A window was "
          "opened; the detector found it independently (shaded). The room crossed "
          "%.0f ppm after %.1f minutes, %.0f%% slower than promised, for %.2f C "
          "rather than %.1f, and stayed below it for %.0f minutes. The dashed line "
          "is the same model run on with the window shut, which is what the advice "
          "was measured against: %.0f ppm by the crossing. Both numbers the pet "
          "offered were the right size; neither was exact."
          % (c_at, slope, TARGET_PPM, PROMISED_MIN, PROMISED_DEG, TARGET_PPM,
             cross_min, 100 * (cross_min / PROMISED_MIN - 1), t_at - t_cross,
             PROMISED_DEG, under_min, cf_at_cross))


if __name__ == "__main__":
    main()
