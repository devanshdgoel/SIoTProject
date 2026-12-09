"""
Fig. 4.6  Forecast skill against persistence, by room, horizon and basis.

Every forecast the system issued was written down before the answer existed,
together with what "nothing changes" predicted at the same instant from the same
information. Scoring happened later, when the actual arrived. Nothing here is a
retrospective fit: the parameters a forecast used are the parameters the system
held at the moment it spoke.

Skill is 1 - MAE(model) / MAE(persistence). Zero is a tie. Positive means the
physics beat "the room stays where it is"; negative means it lost to it.

WHAT THE SPLIT IS FOR. "default" forecasts were issued while that room still had
published defaults for its air-change rate and source term; "learned" ones after
its own fitted parameters took over. The same model, the same code, the same
horizons - only the numbers it was given differ. That is the project's central
claim about learning, and it is the only comparison here that is controlled.

HORIZONS. Two, 30 minutes and 2 hours, because those are the two the system has
ever issued (config.settings.HORIZONS_S). Drawing a curve through two points
would imply a sweep that was never run, so the horizons are drawn as the pair of
measured points they are, with the error floor behind them.

HONEST READING. The desk's learned bars rest on 12 and 6 scored forecasts, a
sample too small to carry any weight, and they are drawn faint and labelled with
their n rather than left to look equal to the bedroom's 1,301 and 1,241. The
desk only acquired learned parameters at the very end of the record, which is
itself the result reported in section 4.2: a room nobody ventilates never earns
an open-window rate.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _style as S                                    # noqa: E402
from config import settings                           # noqa: E402
from storage.database import Database                 # noqa: E402

THIN_N = 60          # below this a bar is drawn faint: it is anecdote, not evidence
BASIS_COLOUR = {"learned": S.MODEL, "default": S.BASELINE}


def main():
    S.use()
    db = Database(settings.DB_PATH)
    rows = [dict(r) for r in db.forecast_skill(days=3650)]
    if not rows:
        print("  no scored forecasts yet")
        return

    rooms = sorted({r["location"] for r in rows})
    horizons = sorted({r["horizon_s"] for r in rows})
    print("Fig. 4.6  skill against persistence")
    print("  horizons issued: %s" % ", ".join("%d min" % (h // 60) for h in horizons))
    print("  %d scored forecasts in all"
          % sum(r["n"] for r in rows))

    # Stacked, not side by side: eight bars with a two-line label under each do
    # not fit in half a page, and the labels were overprinting each other.
    fig, axes = plt.subplots(2, 1, figsize=(S.FULL_W, 4.3),
                             gridspec_kw={"height_ratios": [1.5, 1.0],
                                          "hspace": 0.55})
    ax_s, ax_e = axes

    # ---------------------------------------------------- (a) skill, the claim
    labels, out = [], []
    x = 0
    ticks, ticklab, seps = [], [], []
    for room in rooms:
        for h in horizons:
            start = x
            for basis in ("default", "learned"):
                r = next((q for q in rows if q["location"] == room
                          and q["horizon_s"] == h and q["basis"] == basis), None)
                if r is None:
                    continue
                thin = r["n"] < THIN_N
                ax_s.bar(x, r["skill"], 0.98,
                         color=BASIS_COLOUR[basis], alpha=0.35 if thin else 0.92,
                         edgecolor=BASIS_COLOUR[basis], linewidth=0.7,
                         hatch="//" if thin else None, zorder=3)
                va = "bottom" if r["skill"] >= 0 else "top"
                off = 0.035 if r["skill"] >= 0 else -0.035
                ax_s.text(x, r["skill"] + off, "%+.0f%%" % (100 * r["skill"]),
                          ha="center", va=va, fontsize=6,
                          color=S.ERROR if r["skill"] < 0 else S.MODEL, zorder=4)
                ticks.append(x)
                # The sample size rides on the tick. Floating in the panel it
                # collided with whichever bar happened to be long that week.
                ticklab.append("%s\nn=%d" % (basis, r["n"]))
                out.append([room, h // 60, basis, r["n"], r["mae"],
                            r["naive_mae"], r["bias"], round(r["skill"], 4)])
                # A tick here carries two lines of text, so the bars are spaced
                # to the label rather than to the bar.
                x += 1.2
            seps.append((start - 0.6, x - 1.2))
            labels.append("%s, %d min" % (room, h // 60))
            x += 0.9
        x += 0.8

    ax_s.axhline(0, color=S.MEASURED, lw=0.9, zorder=2)
    ax_s.set_xticks(ticks)
    ax_s.set_xticklabels(ticklab, fontsize=6.2)
    ax_s.set_ylabel("skill against persistence\n(above 0, the physics wins)")
    ax_s.set_ylim(-1.78, 0.58)
    ax_s.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5])
    ax_s.set_yticklabels(["-150%", "-100%", "-50%", "0 (tie)", "+50%"])
    for (lo, hi), room in zip(seps, labels):
        ax_s.annotate(room, xy=((lo + hi) / 2, 0.52), ha="center", va="bottom",
                      fontsize=7, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=S.MODEL, alpha=.92,
                             label="this room's learned parameters"),
               plt.Rectangle((0, 0), 1, 1, color=S.BASELINE, alpha=.92,
                             label="published defaults"),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=S.BASELINE,
                             hatch="//", linewidth=0.7,
                             label="fewer than %d forecasts" % THIN_N)]
    ax_s.legend(handles=handles, loc="lower center", fontsize=6, ncol=3,
                bbox_to_anchor=(0.5, 0.015), columnspacing=1.4,
                handlelength=1.5, handletextpad=0.5, borderaxespad=0.0)
    S.tidy(ax_s)
    S.panel(ax_s, "a", dx=-0.12)

    # ------------------------------------------- (b) the errors behind the skill
    width = 0.36
    pos, plab = [], []
    i = 0
    for room in rooms:
        for h in horizons:
            r = next((q for q in rows if q["location"] == room
                      and q["horizon_s"] == h and q["basis"] == "learned"
                      and q["n"] >= THIN_N), None)
            if r is None:
                r = next((q for q in rows if q["location"] == room
                          and q["horizon_s"] == h and q["basis"] == "default"), None)
            if r is None:
                continue
            ax_e.bar(i - width / 2, r["mae"], width, color=BASIS_COLOUR[r["basis"]],
                     alpha=.92, zorder=3,
                     label="model" if i == 0 else None)
            ax_e.bar(i + width / 2, r["naive_mae"], width, color=S.MEASURED,
                     alpha=.30, zorder=3,
                     label="persistence" if i == 0 else None)
            pos.append(i)
            plab.append("%s\n%d min\n(%s)" % (room, h // 60, r["basis"]))
            i += 1
        i += 0.4
    ax_e.set_xticks(pos)
    ax_e.set_xticklabels(plab, fontsize=5.8)
    ax_e.set_ylabel("mean absolute error, ppm")
    ax_e.legend(fontsize=6, loc="upper right")
    ax_e.set_title("the errors the skill is a ratio of", fontsize=6.5, pad=6,
                   loc="left")
    S.tidy(ax_e)
    S.panel(ax_e, "b", dx=-0.17)

    fig.tight_layout()
    S.save(fig, "fig46_skill_vs_persistence", out,
           ["room", "horizon_min", "basis", "n", "mae_ppm", "persistence_mae_ppm",
            "bias_ppm", "skill"])

    for r in sorted(rows, key=lambda q: (q["location"], q["horizon_s"], q["basis"])):
        print("  %-8s %3d min  %-8s n=%5d  model %6.1f  persistence %6.1f  "
              "bias %+7.1f  skill %+6.1f%%"
              % (r["location"], r["horizon_s"] // 60, r["basis"], r["n"],
                 r["mae"], r["naive_mae"], r["bias"], 100 * r["skill"]))

    bed = {(r["horizon_s"], r["basis"]): r for r in rows if r["location"] == "bedroom"}
    print("\n  CAPTION. Fig. 4.6. Forecast skill against persistence. Skill is "
          "1 - MAE(model)/MAE(persistence), where persistence is \"CO2 stays "
          "where it is\", recorded at the same instant from the same information; "
          "zero is a tie. (a) Every room, horizon and basis the system has issued "
          "forecasts for, with the number of scored forecasts behind each bar. "
          "The bedroom, which has both bases with large samples, is the "
          "controlled comparison: on published defaults the model lost to "
          "persistence by %.0f%% at 30 minutes and %.0f%% at two hours; on its own "
          "learned parameters it beat persistence by %.0f%% and %.0f%%. The desk's "
          "learned bars are hatched because they rest on 12 and 6 forecasts. "
          "(b) The errors the ratio is formed from, so a large skill on small "
          "errors is not mistaken for a large improvement. Learning the room "
          "removed the bias: the bedroom's 30-minute bias falls from %+.0f ppm to "
          "%+.0f ppm."
          % (-100 * bed[(1800, "default")]["skill"],
             -100 * bed[(7200, "default")]["skill"],
             100 * bed[(1800, "learned")]["skill"],
             100 * bed[(7200, "learned")]["skill"],
             bed[(1800, "default")]["bias"], bed[(1800, "learned")]["bias"]))


if __name__ == "__main__":
    main()
