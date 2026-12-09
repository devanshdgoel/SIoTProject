"""Ring-vs-air association analysis.

One row per night, taken from the ring's own sleep window (`sleep_sessions`),
not a fixed clock window. Four pre-declared arms, each corrected for multiple
comparisons within itself:

  A  indoor CO2            (duration-free exposures, sealed bedroom nights)
  B  indoor PM2.5          (PMS5003)
  C  indoor temperature / relative humidity
  D  outdoor air           (Open-Meteo reanalysis + AURN, every night)

plus a within-night negative control: once the shared sleep-architecture
trajectory is removed, CO2 deviation should not track heart-rate deviation.

    python -m analysis.ring_health [--db data/siot.db] [--csv out.csv]

Nothing here is a health claim. n is small, the design is observational and
single-subject, and the arms are reported whether they pass or fail.
"""
from __future__ import annotations

import argparse
import json
import sqlite3

import numpy as np
import pandas as pd
from scipy import stats

# A night needs this much of its sleep window covered by node minutes before
# its exposure is computed at all; below it the night is left blank, not guessed.
MIN_COVER = 0.80
OUTDOOR_PPM = 420.0          # subtracted to turn ppm into "excess over outdoors"
GRID_S = 600                 # within-night resampling step
GRID_TRIM_S = 600            # trimmed from each end of the sleep window

OUTCOMES = [
    "sleep_score", "efficiency", "deep_frac", "rem_frac", "waso_min", "toss",
    "recovery_index", "sleep_hrv_ms", "sleep_rhr_bpm",
    "hr_mean", "hr_min", "hrv_mean", "body_temp",
]


def _obs(con, source, location, metric, kind):
    return pd.read_sql(
        "select ts, value from observations "
        "where source=? and location=? and metric=? and kind=? order by ts",
        con, params=(source, location, metric, kind))


def _ring(con, metric):
    return pd.read_sql(
        "select ts, value from observations "
        "where source='ultrahuman' and metric=? order by ts",
        con, params=(metric,))


def build_nights(con, room="bedroom"):
    """One row per ring sleep session, exposure measured inside that window."""
    sleep = pd.read_sql("select * from sleep_sessions order by day", con)
    co2 = _obs(con, "scd40", room, "co2_ppm", "measured")
    temp = _obs(con, "scd40", room, "indoor_temp_c", "measured")
    rh = _obs(con, "scd40", room, "indoor_rh_pct", "measured")
    pm = _obs(con, "scd40", room, "pm2_5", "measured")
    hr, hrv = _ring(con, "hr_bpm"), _ring(con, "hrv_ms")

    rows = []
    for _, s in sleep.iterrows():
        a, b = int(s.bedtime_start), int(s.bedtime_end)
        mins = (b - a) / 60.0
        w = co2[(co2.ts >= a) & (co2.ts <= b)].value.values
        cover = len(w) / mins if mins else 0.0
        r = {"day": s.day, "start": a, "end": b, "dur_h": mins / 60.0,
             "co2_cover": round(cover, 3)}

        if cover >= MIN_COVER and len(w) > 30:
            start = float(w[:10].mean())
            rise = float(w.max() - start)
            excess = float(np.clip(w - OUTDOOR_PPM, 0, None).mean())
            r.update(
                co2_mean=float(w.mean()), co2_max=float(w.max()),
                co2_p95=float(np.percentile(w, 95)),
                co2_start=start, co2_rise=rise,
                # The two duration-free exposures. Everything else grows with
                # the length of the night and so partly proxies sleep duration,
                # which is itself the strongest driver of every ring outcome.
                co2_rise_rate=rise / (mins / 60.0),
                co2_excess=excess,
            )

        for src, pre, lo in ((temp, "temp", 30), (rh, "rh", 30), (pm, "pm25", 10)):
            v = src[(src.ts >= a) & (src.ts <= b)].value.values
            if len(v) > lo:
                r[pre + "_mean"] = float(v.mean())
                r[pre + "_max"] = float(v.max())
        if "temp_mean" in r:
            v = temp[(temp.ts >= a) & (temp.ts <= b)].value.values
            r["temp_range"] = float(v.max() - v.min())

        for src, name in ((hr, "hr"), (hrv, "hrv")):
            v = src[(src.ts >= a) & (src.ts <= b)].value.values
            if len(v) > 20:
                r[name + "_mean"] = float(v.mean())
                if name == "hr":
                    r["hr_min"] = float(np.percentile(v, 5))

        tot = float(s.total_sleep_s or 0)
        r.update(sleep_score=s.sleep_score, efficiency=s.efficiency_pct,
                 total_sleep_h=tot / 3600.0, toss=s.toss_turns,
                 body_temp=s.avg_body_temp_c,
                 deep_frac=s.deep_s / tot if tot else np.nan,
                 rem_frac=s.rem_s / tot if tot else np.nan)
        try:
            stages = json.loads(s.stages_json)
            r["waso_min"] = sum(
                x["end"] - x["start"] for x in stages
                if str(x.get("type", "")).lower().startswith("awake")) / 60.0
        except Exception:
            pass
        rows.append(r)

    nights = pd.DataFrame(rows)

    daily = pd.read_sql(
        "select metric, ts, value from observations "
        "where source='ultrahuman' and metric like 'daily_%'", con)
    for m in daily.metric.unique():
        sub = daily[daily.metric == m].copy()
        sub["day"] = pd.to_datetime(sub.ts, unit="s").dt.strftime("%Y-%m-%d")
        nights = nights.merge(
            sub[["day", "value"]].rename(columns={"value": m.replace("daily_", "")}),
            on="day", how="left")

    for source, loc, metric, kind, name in (
        ("open_meteo", "home", "pm2_5", "modelled", "out_pm25"),
        ("open_meteo", "home", "european_aqi", "modelled", "out_aqi"),
        ("open_meteo", "home", "outdoor_temp_c", "modelled", "out_temp"),
        ("open_meteo", "home", "wind_ms", "modelled", "out_wind"),
        ("open_meteo", "home", "no2", "modelled", "out_no2"),
        ("aurn", "london_n__kensington", "pm2_5", "measured", "aurn_pm25"),
    ):
        d = _obs(con, source, loc, metric, kind)
        col = []
        for s, e in zip(nights.start, nights.end):
            v = d[(d.ts >= int(s)) & (d.ts <= int(e))].value
            col.append(float(v.mean()) if len(v) >= 3 else np.nan)
        nights[name] = col

    nights["date_ord"] = pd.to_datetime(nights.day).map(
        pd.Timestamp.toordinal).astype(float)
    return nights


def partial_spearman(x, y, controls):
    """Spearman of x and y with `controls` linearly removed, all on ranks.

    Everything is ranked first and the regression is done on the ranks, so the
    adjustment inherits Spearman's indifference to the shape of a distribution:
    a single very stuffy night cannot drag the result the way it would in a
    correlation of raw values. The residuals of x and y against the controls are
    then correlated, which is what "with duration held constant" means here.

    Returns (rho, p, n). The degrees of freedom lose one per control, because a
    control that is itself estimated from these nights costs information - which
    is the whole reason adjustment widens the interval rather than narrowing it.

    The guard refuses fewer than 8 usable nights plus one per control. That is
    not a significance threshold, it is the point below which the number stops
    meaning anything at all.
    """
    mask = np.isfinite(x) & np.isfinite(y)
    for z in controls:
        mask &= np.isfinite(z)
    k = int(mask.sum())
    if k < 8 + len(controls):
        return np.nan, np.nan, k
    rx, ry = stats.rankdata(x[mask]), stats.rankdata(y[mask])
    # The column of ones is the intercept; without it the residuals are forced
    # through the origin and the correlation is wrong rather than merely noisy.
    Z = np.column_stack([np.ones(k)] + [stats.rankdata(z[mask]) for z in controls])

    def resid(v):
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]

    r, _ = stats.pearsonr(resid(rx), resid(ry))
    dof = k - 2 - len(controls)
    t = r * np.sqrt(dof / max(1e-12, 1.0 - r * r))
    return float(r), float(2 * stats.t.sf(abs(t), dof)), k


def _bh(d):
    """Benjamini-Hochberg q within one arm (step-up, monotone from the top).

    Testing thirteen outcomes against several exposures guarantees a few p
    values under 0.05 from noise alone, so a raw p is not evidence here. BH
    controls the share of claimed findings expected to be false, which is the
    right question for a screen: Bonferroni would control the chance of ANY
    false finding, and on a single-subject study with this many tests it would
    reject everything including a real effect.

    The reversed cumulative minimum enforces monotonicity - a q may never be
    larger than the q of a less significant test - which is the step-up part.
    Applied within an arm, never across all four: the arms were declared in
    advance as separate questions, and pooling them would punish the CO2 tests
    for the existence of the outdoor ones.
    """
    d = d.sort_values("p").reset_index(drop=True)
    raw = (d.p * len(d) / (d.index + 1)).values
    d["q"] = np.minimum.accumulate(raw[::-1])[::-1].clip(0, 1).round(3)
    return d


def arm(nights, exposures, controls, label, show=10):
    """Run one pre-declared arm: every exposure against every outcome.

    Each pair is reported twice, raw and adjusted for this arm's controls, and
    both are printed whether they pass or fail. Reporting only the survivors
    would turn a screen into a fishing expedition, and the failures are the
    finding in this project: see section 4.5.
    """
    rows = []
    Z = [nights[c].values for c in controls if c in nights]
    for e in exposures:
        if e not in nights:
            continue
        for o in OUTCOMES:
            if o not in nights:
                continue
            # Pairwise-complete: a night missing this outcome is dropped from
            # this pair only. Dropping it everywhere would quietly shrink every
            # other test to the size of the sparsest ring field.
            m = nights[e].notna() & nights[o].notna()
            if m.sum() < 8:
                continue
            rho, p = stats.spearmanr(nights[e][m], nights[o][m])
            pr, pp, _ = partial_spearman(nights[e].values, nights[o].values, Z)
            rows.append(dict(exposure=e, outcome=o, n=int(m.sum()),
                             rho=round(rho, 3), p=round(p, 4),
                             rho_adj=round(pr, 3) if np.isfinite(pr) else None,
                             p_adj=round(pp, 4) if np.isfinite(pp) else None))
    if not rows:
        print("\n=== " + label + ": no night had enough data ===")
        return pd.DataFrame()
    d = _bh(pd.DataFrame(rows))
    print("\n=== " + label + " ===")
    print("    controls: " + (", ".join(controls) or "none")
          + ";  %d tests, BH-corrected" % len(d))
    print(d.head(show).to_string(index=False))
    return d


def within_night(con, nights, room="bedroom"):
    """Negative control. Remove the shared time-since-onset trajectory from both
    CO2 and heart rate, then look for anything left. Deep sleep lowers HR while
    CO2 keeps climbing, so an uncorrected within-night correlation is guaranteed
    and meaningless; what matters is whether it survives detrending."""
    co2 = _obs(con, "scd40", room, "co2_ppm", "measured")
    hr = _ring(con, "hr_bpm")
    out = []
    for _, s in nights.iterrows():
        a, b = int(s.start), int(s.end)
        cw = co2[(co2.ts >= a) & (co2.ts <= b)]
        hw = hr[(hr.ts >= a) & (hr.ts <= b)]
        if len(cw) < 200 or len(hw) < 40:
            continue
        grid = np.arange(a + GRID_TRIM_S, b - GRID_TRIM_S, GRID_S)
        ci = np.interp(grid, cw.ts, cw.value)
        hi = np.array([
            hw.value[(hw.ts >= t - GRID_S / 2) & (hw.ts < t + GRID_S / 2)].mean()
            for t in grid])
        m = np.isfinite(ci) & np.isfinite(hi)
        if m.sum() < 20:
            continue
        t = (grid[m] - a) / 3600.0
        D = np.column_stack([np.ones(m.sum()), t, t ** 2, t ** 3])

        def resid(v, D=D):
            return v - D @ np.linalg.lstsq(D, v, rcond=None)[0]

        r, p = stats.spearmanr(resid(ci[m]), resid(hi[m]))
        out.append((s.day, int(m.sum()), round(r, 3), round(p, 4)))
    w = pd.DataFrame(out, columns=["day", "k", "rho", "p"])
    if w.empty:
        return w
    pos = int((w.rho > 0).sum())
    z = np.arctanh(w.rho.clip(-0.999, 0.999))
    prec = (w.k - 3).values
    zbar = float((z * prec).sum() / prec.sum())
    se = float(np.sqrt(1.0 / prec.sum()))
    print("\n=== within-night negative control (cubic in time-since-onset removed) ===")
    print(w.to_string(index=False))
    print("    nights=%d  median rho=%+.3f  positive=%d/%d  sign-test p=%.3f"
          % (len(w), w.rho.median(), pos, len(w),
             stats.binomtest(pos, len(w)).pvalue))
    print("    pooled rho=%+.3f [%+.3f, %+.3f]  p=%.2g"
          % (np.tanh(zbar), np.tanh(zbar - 1.96 * se), np.tanh(zbar + 1.96 * se),
             2 * stats.norm.sf(abs(zbar / se))))
    return w


def robustness(nights, exposure="co2_rise_rate",
               outcomes=("hr_min", "sleep_rhr_bpm", "hr_mean", "sleep_hrv_ms")):
    """Escalating controls, then leave-one-night-out, on the headline pair.
    With n about 16 the widest control set has very few degrees of freedom left,
    so leave-one-out on the raw coefficient is the more trustworthy of the two."""
    if exposure not in nights:
        return
    ladder = [
        ("raw", []),
        ("+duration", ["total_sleep_h"]),
        ("+indoor temp", ["total_sleep_h", "temp_mean"]),
        ("+outdoor temp, wind", ["total_sleep_h", "temp_mean", "out_temp", "out_wind"]),
        ("+date", ["total_sleep_h", "temp_mean", "out_temp", "out_wind", "date_ord"]),
    ]
    print("\n=== robustness of " + exposure + " ===")
    bits = []
    for c in ("temp_mean", "out_temp", "out_wind", "date_ord", "total_sleep_h",
              "co2_start", "rh_mean"):
        if c not in nights:
            continue
        m = nights[exposure].notna() & nights[c].notna()
        if m.sum() < 8:
            continue
        bits.append("%s rho=%+.2f" % (c, stats.spearmanr(
            nights[exposure][m], nights[c][m])[0]))
    print("    confounders: " + ", ".join(bits))
    for o in outcomes:
        if o not in nights:
            continue
        parts = []
        for lab, cs in ladder:
            r, p, _ = partial_spearman(
                nights[exposure].values, nights[o].values,
                [nights[c].values for c in cs if c in nights])
            parts.append("%s %+.2f (p=%.3f)" % (lab, r, p)
                         if np.isfinite(r) else lab + " -")
        print("    %-15s %s" % (o, " | ".join(parts)))
    v = nights.dropna(subset=[exposure, outcomes[0]])
    if len(v) >= 8:
        rs = [stats.spearmanr(v.drop(v.index[i])[exposure],
                              v.drop(v.index[i])[outcomes[0]])[0]
              for i in range(len(v))]
        print("    leave-one-out on %s ~ %s: n=%d, rho %+.3f to %+.3f, same sign: %s"
              % (exposure, outcomes[0], len(v), min(rs), max(rs),
                 len({r > 0 for r in rs}) == 1))


def main(argv=None):
    """Build the night table, run the four arms in their declared order, then
    the robustness checks and the within-night negative control.

    The order is the point. The arms are fixed in the source, above the data, so
    the analysis cannot be reordered after seeing which one looked promising.
    Every control for an indoor arm includes total_sleep_h, because time in the
    room drives both the exposure and most of the ring's outcomes and is the
    confounder this study lives or dies by.
    """
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/siot.db")
    ap.add_argument("--room", default="bedroom")
    ap.add_argument("--csv", help="write the per-night table here")
    a = ap.parse_args(argv)

    # Opened read-only. This script is run by hand, often while collection is
    # running, and an analysis has no business being able to write.
    con = sqlite3.connect("file:%s?mode=ro" % a.db, uri=True)
    nights = build_nights(con, a.room)
    have = int(nights.get("co2_rise_rate", pd.Series(dtype=float)).notna().sum())
    print("%d ring nights; %d with >=%.0f%% CO2 coverage in %s"
          % (len(nights), have, MIN_COVER * 100, a.room))

    arm(nights, ["co2_rise_rate", "co2_excess", "co2_max", "co2_mean", "co2_start"],
        ["total_sleep_h", "temp_mean"], "ARM A - indoor CO2")
    arm(nights, ["pm25_mean", "pm25_max"], ["total_sleep_h"], "ARM B - indoor PM2.5")
    arm(nights, ["temp_mean", "rh_mean"], ["total_sleep_h"], "ARM C - indoor temp / RH")
    arm(nights, ["out_pm25", "out_aqi", "out_no2", "out_temp", "out_wind", "aurn_pm25"],
        ["total_sleep_h"], "ARM D - outdoor air")

    robustness(nights)
    within_night(con, nights, a.room)

    if a.csv:
        nights.to_csv(a.csv, index=False)
        print("\nwrote " + a.csv)
    return nights


if __name__ == "__main__":
    main()
