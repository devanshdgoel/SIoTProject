"""
drivers.py

Does anything in the outside world explain what the rooms do?

Four questions are asked here, each pairing two sources that share no arithmetic,
so an agreement means something and a disagreement is informative:

  1. Does wind or indoor-outdoor temperature predict the fitted air-change rate?
  2. Does the night's CO2 predict how the occupant slept?
  3. Does the bedroom's cheap optical particle counter agree with DEFRA's
     reference analysers, and with Open-Meteo's 11 km model?
  4. Does the baseline each room decays towards agree with modelled outdoor CO2?

Three of the four answers are negative, which is why they are computed in one
place and published rather than left in a notebook. The sleep one in particular
needs care: hours above a threshold is partly a measure of how long the occupant
was in the room, so it correlates with sleep duration whatever the air is doing.
Every sleep correlation is therefore reported twice, raw and with sleep duration
partialled out, and the second is the one worth reading.

Returns plain dicts and lists so `dashboard/snapshot.py` can publish them and
`analysis/figures.py` can plot them without either importing pandas twice.
"""

import math

import numpy as np
import pandas as pd

# A correlation on a handful of points is noise with a decimal point, so each
# block names its own floor rather than sharing one.
MIN_DECAYS = 8
MIN_NIGHTS = 8
MIN_HOURS = 48

# The indoor baseline the bedroom decays towards, used as the zero for a CO2
# dose. Taken from the room rather than from outdoor air, because the reservoir
# behind it is the rest of the flat, not the street.
DOSE_BASE_PPM = 574.0


def _spearman(x, y):
    """Rank correlation with a two-sided p-value, and None when it is unusable."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 4:
        return None
    x, y = x[ok], y[ok]
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    # t approximation; exact permutation is not worth the dependency at these n.
    if abs(rho) >= 1.0:
        p = 0.0
    else:
        t = rho * math.sqrt((n - 2) / (1 - rho * rho))
        p = float(_t_sf(abs(t), n - 2) * 2)
    return {"n": n, "rho": round(rho, 3), "p": round(p, 4)}


# ----------------------------------------------------------------------------
# The next three functions compute a t-distribution p-value from scratch. scipy
# is a dependency of the analysis package but NOT of the dashboard, which calls
# this module on a request thread; importing scipy there costs a second of
# start-up and pulls a large stack into a process that exists to serve JSON. The
# maths is standard and short enough to carry.
#
# The chain is: p-value <- upper tail of t <- regularised incomplete beta <- its
# continued fraction. Each is a textbook identity; see Numerical Recipes 6.4.
# ----------------------------------------------------------------------------
def _t_sf(t, df):
    """Upper tail of Student's t: the probability of exceeding `t` by chance.

    Uses the identity that relates the t tail to the incomplete beta with the
    substitution x = df / (df + t^2), which maps a t of zero to x = 1 and a
    large t towards x = 0.
    """
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    return 0.5 * _betainc(df / 2.0, 0.5, x)


def _betainc(a, b, x):
    """Regularised incomplete beta I_x(a,b), by continued fraction (NR 6.4).

    The fraction converges quickly on one side of x = (a+1)/(a+b+2) and slowly
    on the other, so the branch below evaluates the mirrored problem and uses
    the symmetry I_x(a,b) = 1 - I_(1-x)(b,a) rather than grinding through the
    slow case. Logarithms throughout: the gamma functions overflow a float
    directly at quite modest degrees of freedom.
    """
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta + b * math.log(1 - x) + a * math.log(x)) \
        * _betacf(b, a, 1 - x) / b


def _betacf(a, b, x, iters=200, eps=3e-12):
    """Lentz's method for the continued fraction behind _betainc.

    Transcribed from Numerical Recipes 6.4 and deliberately left in its
    published shape, variable names included, so it can be checked line by line
    against the source rather than against a tidied version of it.

    The algorithm evaluates the fraction forwards, carrying a numerator ratio
    `c` and a denominator ratio `d` and multiplying their product into `h` one
    term at a time. Each iteration does this twice because the fraction's even
    and odd terms have different forms. The 1e-30 floors are Lentz's fix for the
    one failure mode of the method: a term that lands exactly on zero would
    divide and take the whole result to infinity, so zero is nudged to something
    negligible instead. It converges in well under ten passes at the degrees of
    freedom seen here; `iters` is a backstop, not a working limit.
    """
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1e-30 if abs(d) < 1e-30 else d
    d = 1.0 / d
    h = d
    for m in range(1, iters):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1e-30 if abs(d) < 1e-30 else d
        c = 1e-30 if abs(c) < 1e-30 else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1e-30 if abs(d) < 1e-30 else d
        c = 1e-30 if abs(c) < 1e-30 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _partial(x, y, z):
    """Correlate x with y after taking a straight line in z out of both.

    This is the whole reason this module exists. "Hours above 1400 ppm" rises
    with how long the occupant stayed in the room, and so does sleep duration,
    so the two correlate without the air having done anything. Removing the
    duration from both sides leaves whatever the air itself explains.
    """
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 5:
        return None
    x, y, z = x[ok], y[ok], z[ok]
    if np.ptp(z) == 0:
        return _spearman(x, y)
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return _spearman(rx, ry)


# --------------------------------------------------------------- 1. weather
def weather(db):
    """Fitted air-change rate against the two drivers theory offers.

    Infiltration theory says lambda^2 grows with the indoor-outdoor temperature
    difference (buoyancy) and with the square of wind speed. Both predictors are
    stored on every decay row already, so this needs no new fitting - only the
    marginal correlations, because three coefficients cannot be identified from
    this many departure-anchored events.
    """
    with db.conn() as c:
        rows = [dict(r) for r in c.execute(
            "SELECT location, start_ts, lambda_h, inferred, delta_t_c, wind_ms "
            "FROM decay_events WHERE lambda_h IS NOT NULL").fetchall()]
    if not rows:
        return {"groups": [], "points": []}
    df = pd.DataFrame(rows)
    df["dt_abs"] = df.delta_t_c.abs()

    groups = []
    for loc in sorted(df.location.unique()):
        for cls in ("sealed", "ventilated"):
            s = df[(df.location == loc) & (df.inferred == cls)]
            if len(s) < MIN_DECAYS:
                continue
            groups.append({
                "location": loc, "class": cls, "n": len(s),
                "lambda_median": round(float(s.lambda_h.median()), 3),
                "wind": _spearman(s.wind_ms, s.lambda_h),
                "wind2": _spearman(s.wind_ms ** 2, s.lambda_h),
                "dt": _spearman(s.dt_abs, s.lambda_h),
                "dt_sq": _spearman(s.dt_abs, s.lambda_h ** 2),
                # The two predictors are not independent of each other here:
                # in this record windy days are mild days, so a correlation
                # with one is partly a correlation with the other.
                "wind_vs_dt": _spearman(s.wind_ms, s.dt_abs),
            })
    points = [{"location": r.location, "ts": int(r.start_ts), "cls": r.inferred,
               "lambda_h": round(float(r.lambda_h), 4),
               "wind_ms": None if pd.isna(r.wind_ms) else round(float(r.wind_ms), 2),
               "dt_c": None if pd.isna(r.dt_abs) else round(float(r.dt_abs), 2)}
              for r in df.itertuples()]
    return {"groups": groups, "points": points}


# ------------------------------------------------------------------ 2. sleep
def sleep(db, base_ppm=DOSE_BASE_PPM):
    """Night air against how the occupant slept, raw and duration-adjusted."""
    with db.conn() as c:
        nights = [dict(r) for r in c.execute(
            "SELECT day, bedtime_start, bedtime_end, total_sleep_s, deep_s, rem_s, "
            "efficiency_pct, sleep_score, toss_turns FROM sleep_sessions "
            "WHERE bedtime_start IS NOT NULL AND bedtime_end IS NOT NULL "
            "ORDER BY day").fetchall()]
        daily = [dict(r) for r in c.execute(
            "SELECT ts, metric, value FROM observations WHERE source='ultrahuman' "
            "AND metric IN ('daily_recovery_index','daily_sleep_hrv_ms',"
            "'daily_sleep_rhr_bpm')").fetchall()]
        air = [dict(r) for r in c.execute(
            "SELECT ts, metric, value FROM observations WHERE source='scd40' "
            "AND location='bedroom' AND metric IN "
            "('co2_ppm','indoor_temp_c','indoor_rh_pct','pm2_5')").fetchall()]
    if not nights or not air:
        return {"nights": [], "tests": [], "summary": {}}

    dd = pd.DataFrame(daily)
    if len(dd):
        dd["day"] = pd.to_datetime(dd.ts, unit="s", utc=True).dt.strftime("%Y-%m-%d")
        dd = dd.pivot_table(index="day", columns="metric", values="value",
                            aggfunc="last")
    grid = pd.DataFrame(air).pivot_table(index="ts", columns="metric",
                                         values="value", aggfunc="mean")

    out = []
    for nrow in nights:
        a, b = nrow["bedtime_start"], nrow["bedtime_end"]
        w = grid[(grid.index >= a) & (grid.index <= b)]
        co2 = w.get("co2_ppm", pd.Series(dtype=float)).dropna()
        # Two hours of readings is the floor: a night the node missed cannot
        # contribute an exposure, and a part-night would understate the dose.
        if len(co2) < 120:
            continue
        hours = len(co2) / 60.0
        slept = (nrow["total_sleep_s"] or 0) / 3600.0 or None
        rec = dd.loc[nrow["day"]].to_dict() if len(dd) and nrow["day"] in dd.index else {}
        out.append({
            "day": nrow["day"], "minutes": len(co2),
            "co2_mean": round(float(co2.mean()), 1),
            "co2_max": round(float(co2.max()), 1),
            # Mean excess over the room's own baseline: a dose that does not
            # grow just because the occupant stayed longer.
            "excess_ppm": round(float((co2 - base_ppm).clip(lower=0).mean()), 1),
            "frac_over_1000": round(float((co2 > 1000).sum()) / len(co2), 3),
            "temp_mean": _m(w, "indoor_temp_c"),
            "rh_mean": _m(w, "indoor_rh_pct"),
            "pm_mean": _m(w, "pm2_5"),
            "hours_in_room": round(hours, 2),
            "sleep_h": None if slept is None else round(slept, 2),
            "efficiency_pct": nrow["efficiency_pct"],
            "sleep_score": nrow["sleep_score"],
            "deep_h": _h(nrow["deep_s"]), "rem_h": _h(nrow["rem_s"]),
            "toss_turns": nrow["toss_turns"],
            "recovery": _g(rec, "daily_recovery_index"),
            "hrv_ms": _g(rec, "daily_sleep_hrv_ms"),
            "rhr_bpm": _g(rec, "daily_sleep_rhr_bpm"),
        })
    if len(out) < MIN_NIGHTS:
        return {"nights": out, "tests": [], "summary": {"too_few": True}}

    df = pd.DataFrame(out)
    EXPOSURE = [("co2_mean", "mean CO₂"), ("co2_max", "peak CO₂"),
                ("excess_ppm", "mean CO₂ over baseline"),
                ("frac_over_1000", "share of night over 1000 ppm"),
                ("temp_mean", "mean temperature"), ("rh_mean", "mean humidity"),
                ("pm_mean", "mean PM2.5")]
    OUTCOME = [("sleep_h", "sleep duration"), ("efficiency_pct", "efficiency"),
               ("sleep_score", "sleep score"), ("deep_h", "deep sleep"),
               ("rem_h", "REM sleep"), ("toss_turns", "restlessness"),
               ("recovery", "recovery index"), ("hrv_ms", "overnight HRV"),
               ("rhr_bpm", "resting heart rate")]
    tests = []
    for ekey, elabel in EXPOSURE:
        for okey, olabel in OUTCOME:
            if ekey not in df or okey not in df:
                continue
            raw = _spearman(df[ekey], df[okey])
            if raw is None or raw["n"] < MIN_NIGHTS:
                continue
            # Sleep duration cannot be adjusted for itself.
            adj = None if okey == "sleep_h" else _partial(df[ekey], df[okey],
                                                          df["sleep_h"])
            tests.append({"exposure": ekey, "exposure_label": elabel,
                          "outcome": okey, "outcome_label": olabel,
                          "raw": raw, "adjusted": adj})
    adj = [t for t in tests if t["adjusted"]]
    alpha = 0.05 / len(adj) if adj else None
    summary = {
        "nights": len(df), "tests": len(tests), "adjusted_tests": len(adj),
        "bonferroni_alpha": None if alpha is None else round(alpha, 5),
        "raw_below_05": sum(1 for t in tests if t["raw"]["p"] < 0.05),
        "adjusted_below_05": sum(1 for t in adj if t["adjusted"]["p"] < 0.05),
        "adjusted_surviving": sum(1 for t in adj
                                  if alpha and t["adjusted"]["p"] < alpha),
        "expected_by_chance": round(0.05 * len(adj), 1) if adj else None,
        "median_night_ppm": round(float(df.co2_mean.median()), 0),
        "share_of_nights_over_1000": round(float((df.frac_over_1000 > 0.5).mean()), 2),
    }
    return {"nights": out, "tests": tests, "summary": summary}


def _m(w, col):
    s = w.get(col, pd.Series(dtype=float)).dropna()
    return None if s.empty else round(float(s.mean()), 2)


def _h(secs):
    return None if not secs else round(secs / 3600.0, 2)


def _g(d, k):
    v = d.get(k)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


# -------------------------------------------------------------- 3. particles
def particles(db):
    """The bedroom's £20 optical counter against DEFRA reference analysers.

    This is the one cross-source check in the project that uses an instrument
    class above its own. AURN sites are reference-grade; Open-Meteo is a model
    on an 11 km grid. If the cheap sensor tracks the analysers at least as well
    as the model does, the sensor is doing real work.
    """
    with db.conn() as c:
        # quality != 'ok' is not noise to be averaged in: DEFRA publishes -99 as
        # its no-data sentinel, which the AURN collector already flags, and 36 of
        # those would drag a correlation and put a -99 spike on the chart.
        rows = [dict(r) for r in c.execute(
            "SELECT ts, source, metric, location, value FROM observations "
            "WHERE metric='pm2_5' AND value IS NOT NULL AND kind!='forecast' "
            "AND (quality IS NULL OR quality='ok')"
        ).fetchall()]
    if not rows:
        return {"series": {}, "tests": [], "summary": {}}
    df = pd.DataFrame(rows)

    def hourly(mask, name):
        s = df[mask].groupby("ts", as_index=False).value.mean()
        if s.empty:
            return None
        ser = pd.Series(s.value.values,
                        index=pd.to_datetime(s.ts, unit="s", utc=True))
        return ser.resample("1h").mean().rename(name)

    indoor = hourly((df.source == "scd40") & (df.location == "bedroom"), "indoor")
    if indoor is None:
        return {"series": {}, "tests": [], "summary": {}}
    cols = [indoor]
    names = {}
    model = hourly(df.source == "open_meteo", "open_meteo")
    if model is not None:
        cols.append(model)
        names["open_meteo"] = "Open-Meteo model, 11 km grid"
    for site in sorted(df[df.source == "aurn"].location.unique()):
        s = hourly((df.source == "aurn") & (df.location == site), site)
        if s is not None:
            cols.append(s)
            names[site] = site.replace("london_", "").replace("__", " ") \
                               .replace("_", " ").title() + " (AURN)"
    X = pd.concat(cols, axis=1).dropna(subset=["indoor"])
    aurn_cols = [k for k in names if k != "open_meteo"]
    if aurn_cols:
        X["aurn_mean"] = X[aurn_cols].mean(axis=1)
        names["aurn_mean"] = "AURN reference mean"

    tests = []
    for key, label in names.items():
        if key not in X:
            continue
        both = X[["indoor", key]].dropna()
        if len(both) < MIN_HOURS:
            continue
        st = _spearman(both.indoor, both[key])
        tests.append({
            "against": key, "label": label, "hours": len(both),
            "spearman": st,
            "pearson": round(float(np.corrcoef(both.indoor, both[key])[0, 1]), 3),
            # Indoor over outdoor: below 1 means the envelope removes particles,
            # above 1 means the room is making its own.
            "ratio": round(float(both.indoor.median() /
                                 max(both[key].median(), 1e-9)), 3),
        })
    tests.sort(key=lambda t: -abs(t["pearson"]))
    best_ref = next((t for t in tests if t["against"] == "aurn_mean"), None)
    model_t = next((t for t in tests if t["against"] == "open_meteo"), None)
    summary = {
        "hours": int(len(X)),
        "reference_r": best_ref["pearson"] if best_ref else None,
        "model_r": model_t["pearson"] if model_t else None,
        "reference_beats_model": bool(best_ref and model_t and
                                      best_ref["pearson"] > model_t["pearson"]),
        # Above 1 means the bedroom is a net source of particles, not a
        # filter: cooking and the room itself, not the street.
        "indoor_outdoor_ratio": best_ref["ratio"] if best_ref else None,
    }
    keep = ["indoor"] + [k for k in ("aurn_mean", "open_meteo") if k in X]
    thin = X[keep].dropna().rename_axis("t").reset_index()
    step = max(1, len(thin) // 400)
    series = {k: [[int(t.timestamp()), round(float(v), 2)]
                  for t, v in zip(thin["t"][::step], thin[k][::step])]
              for k in keep}
    return {"series": series, "labels": names, "tests": tests, "summary": summary}


# --------------------------------------------------------------- 4. baseline
def baseline(db):
    """The level each room decays towards, against modelled outdoor CO2.

    The gap is the project's main finding, so it is computed rather than quoted:
    if the rooms exchanged with outdoor air the two would agree.
    """
    with db.conn() as c:
        model = [r[0] for r in c.execute(
            "SELECT value FROM observations WHERE source='open_meteo' "
            "AND metric='co2_outdoor_ppm' AND kind='modelled' "
            "AND value IS NOT NULL").fetchall()]
        learned = [dict(r) for r in c.execute(
            "SELECT location, value, stderr, n FROM room_params "
            "WHERE param='c_out'").fetchall()]
    if not model or not learned:
        return {}
    m = pd.Series(model)
    rooms = [{"location": r["location"], "c_out": round(r["value"], 1),
              "stderr": None if r["stderr"] is None else round(r["stderr"], 1),
              "n": r["n"], "above_model": round(r["value"] - float(m.median()), 1)}
             for r in sorted(learned, key=lambda r: r["location"])]
    return {"model_median": round(float(m.median()), 1),
            "model_p5": round(float(m.quantile(0.05)), 1),
            "model_p95": round(float(m.quantile(0.95)), 1),
            "model_n": len(model), "rooms": rooms}


def build(db):
    """Everything above, in one dict, for the snapshot and the figures."""
    return {"weather": weather(db), "sleep": sleep(db),
            "particles": particles(db), "baseline": baseline(db)}
