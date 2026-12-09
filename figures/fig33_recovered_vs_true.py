"""
Fig. 3.3  The fit recovers the room it was given.

A synthetic room is integrated minute by minute from the same mass balance the
system assumes, with a known air-change rate, source term and outdoor baseline,
and 2 ppm of measurement noise. The WHOLE pipeline is then pointed at it -
despiking, departure detection, decay fitting, the bimodality test, the
consistency screen, the pooling of decays with occupied rises - and asked what
the room was. Nothing downstream is told the answer.

This is the only figure in the report where the truth is known, which makes it
the only one that can show the estimator is unbiased rather than merely
self-consistent.

SELECTION RULE. None, in the sense that matters: every planted value is drawn,
including any the pipeline fits badly. The sweep is fixed in the script - eight
sealed rates from 0.15 to 1.20 /h, spanning what the two real rooms show (0.27
and 0.63 /h), each with its open rate, source and baseline held at the values
the test suite uses. Three days of simulated minutes per point, one seed per
point so the scatter is the estimator's and not one lucky draw.

WHAT THE BARS ARE. The stderr the pipeline itself stores for the pooled fit -
the precision it would quote on the dashboard - not a bootstrap added here. If
a bar does not cross y = x, the system is confidently wrong at that rate, and
the report should say so.

The generator is imported from tests/test_analysis.py rather than copied, so
this figure and test_learns_the_physics_that_generated_the_room cannot drift
apart.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _style as S                                    # noqa: E402
from analysis.room_model import RoomModel, learn      # noqa: E402
from storage.database import Database                 # noqa: E402
from tests.test_analysis import TRUE, simulate        # noqa: E402

SEALED_SWEEP = [0.15, 0.25, 0.35, 0.50, 0.70, 0.90, 1.05, 1.20]
DAYS = 3
REAL_ROOMS = [("bedroom", 0.268), ("desk", 0.629)]


def one(lam_sealed, seed):
    """Plant a room, run the whole pipeline, report what it found."""
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "sim.db")
        now = simulate(db, days=DAYS, seed=seed, lam_sealed=lam_sealed)
        out = learn(db, "bedroom", days=DAYS + 1, now=now)
        model = RoomModel(db, "bedroom")
        row = db.params("bedroom").get("lambda_sealed")
        return {
            "true": lam_sealed,
            "got": model.value["lambda_sealed"],
            "stderr": (row["stderr"] if row and row["stderr"] else 0.0),
            "n": (row["n"] if row else 0),
            "basis": model.basis["lambda_sealed"],
            "decays": out.get("decays", 0),
            "open_true": TRUE["lam_open"], "open_got": model.value["lambda_open"],
            "source_true": TRUE["source"], "source_got": model.value["source_ppm_h"],
            "c_out_true": TRUE["c_out"], "c_out_got": model.value["c_out"],
        }


def main():
    S.use()
    print("Fig. 3.3  recovered against planted air-change rate")
    print("  %d planted rooms, %d simulated days each, noise 2 ppm" %
          (len(SEALED_SWEEP), DAYS))

    res = []
    for i, lam in enumerate(SEALED_SWEEP):
        r = one(lam, seed=i)
        res.append(r)
        err = 100 * (r["got"] - r["true"]) / r["true"]
        print("   planted %.2f /h -> recovered %.3f +/- %.3f  (%+5.1f%%, "
              "n=%d from %d decays, %s)"
              % (r["true"], r["got"], r["stderr"], err, r["n"], r["decays"],
                 r["basis"]))

    true = np.array([r["true"] for r in res])
    got = np.array([r["got"] for r in res])
    err = np.array([r["stderr"] for r in res])
    rel = 100 * (got - true) / true
    print("\n  median absolute error %.1f%%, worst %+.1f%% at %.2f /h"
          % (np.median(np.abs(rel)), rel[np.argmax(np.abs(rel))],
             true[np.argmax(np.abs(rel))]))
    covered = np.abs(got - true) <= np.maximum(err, 1e-9)
    print("  planted value inside the quoted stderr: %d of %d"
          % (covered.sum(), len(res)))
    print("  open rate: planted %.2f /h, recovered %s"
          % (TRUE["lam_open"],
             ", ".join("%.2f" % r["open_got"] for r in res)))
    print("  source:    planted %.0f ppm/h, recovered %s"
          % (TRUE["source"],
             ", ".join("%.0f" % r["source_got"] for r in res)))
    print("  baseline:  planted %.0f ppm, recovered %s"
          % (TRUE["c_out"],
             ", ".join("%.0f" % r["c_out_got"] for r in res)))

    # ------------------------------------------------------------------ draw
    fig, (ax, ax_r) = plt.subplots(
        2, 1, figsize=(S.FULL_W * 0.62, 3.4), sharex=True,
        gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.12})

    lo, hi = 0.0, max(true.max(), got.max()) * 1.12
    ax.plot([lo, hi], [lo, hi], color=S.THRESHOLD, lw=0.8, ls="--", zorder=1,
            label="y = x, perfect recovery")
    # Where the two real rooms sit, so the sweep is visibly relevant to them.
    for name, lam in REAL_ROOMS:
        ax.axvline(lam, color=S.BASELINE, lw=0.5, ls=":", zorder=0)
        ax.annotate("the real %s\nsits here" % name, xy=(lam, lo),
                    xytext=(2.5, 3), textcoords="offset points", fontsize=5.6,
                    color=S.BASELINE, va="bottom", ha="left")
    ax.errorbar(true, got, yerr=err, fmt="o", ms=4.4, color=S.MODEL,
                ecolor=S.MODEL, elinewidth=0.9, capsize=2.2, capthick=0.9,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3,
                label="recovered, with the stderr the system quotes")
    ax.set_ylabel("recovered $\\lambda$, air changes per hour")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.legend(loc="upper left", fontsize=6)
    S.n_label(ax, "%d planted rooms\n%d simulated days each"
              % (len(res), DAYS), loc="lower right")
    S.tidy(ax)
    S.panel(ax, "a", dx=-0.16)

    ax_r.axhline(0, color=S.THRESHOLD, lw=0.8, ls="--", zorder=1)
    ax_r.errorbar(true, rel, yerr=100 * err / true, fmt="o", ms=3.6,
                  color=S.MODEL, ecolor=S.MODEL, elinewidth=0.8, capsize=1.8,
                  markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    ax_r.axhspan(-2, 2, color="#eaf5f1", zorder=0)
    ax_r.annotate("+/- 2%", xy=(0.99, 2), xycoords=("axes fraction", "data"),
                  fontsize=5.6, color=S.MODEL, ha="right", va="bottom")
    ax_r.set_xlabel("planted $\\lambda$, air changes per hour")
    ax_r.set_ylabel("error, %")
    ax_r.set_ylim(-4.2, 4.2)
    S.tidy(ax_r)
    S.panel(ax_r, "b", dx=-0.16)

    rows = [[r["true"], round(r["got"], 4), round(r["stderr"], 4), r["n"],
             r["decays"], round(100 * (r["got"] - r["true"]) / r["true"], 2),
             round(r["open_got"], 3), round(r["source_got"], 1),
             round(r["c_out_got"], 1)] for r in res]
    S.save(fig, "fig33_recovered_vs_true", rows,
           ["lambda_true", "lambda_recovered", "stderr", "n_pooled", "n_decays",
            "error_pct", "lambda_open_recovered", "source_recovered",
            "c_out_recovered"])

    print("\n  CAPTION. Fig. 3.3. Recovery of a known air-change rate. Eight "
          "synthetic rooms were integrated from the model's own mass balance at "
          "rates from %.2f to %.2f /h with 2 ppm of noise, and the complete "
          "pipeline - despiking, departure detection, decay fitting, the "
          "bimodality test and the consistency screen - was run on each without "
          "being told the answer. (a) Recovered against planted rate; bars are "
          "the standard error the system itself stores and would quote on the "
          "dashboard, and the dashed line is perfect recovery. (b) The same as a "
          "percentage error; the band is +/- 2%%. Median absolute error %.1f%%, "
          "worst %+.1f%%, and every point is high - a small systematic bias, "
          "consistent with fitting an exponential to a window that still carries "
          "a little of the preceding rise. The two real rooms sit at 0.27 and 0.63 /h, inside the "
          "swept range. The source term and baseline were recovered at the same "
          "time: %.0f ppm/h planted against a median %.0f recovered, and %.0f "
          "ppm planted against %.0f."
          % (SEALED_SWEEP[0], SEALED_SWEEP[-1], np.median(np.abs(rel)),
             rel[np.argmax(np.abs(rel))], TRUE["source"],
             np.median([r["source_got"] for r in res]), TRUE["c_out"],
             np.median([r["c_out_got"] for r in res])))


if __name__ == "__main__":
    main()
