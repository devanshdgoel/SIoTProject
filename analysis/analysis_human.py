"""
analysis_human.py

Turns the learned room model into the two things the pet actually does: an
expression and one short suggestion.

The chain each run is the same:
    score yesterday's forecasts -> re-fit the rooms -> read the present ->
    predict forward -> decide -> write the display, the events and the new forecasts

Two design decisions are worth knowing about.

Forecasts are written down before their outcome is known. That costs nothing now and
buys the only honest evidence that the system is improving: the mean absolute error
of those rows, grouped by the day they were issued.

Health data changes how strict the thresholds are, never what the physics says. A
poor recovery score does not mean CO2 caused it; it means the cost of a stuffy room
tonight is higher than usual, so be more cautious. The adjustment is bounded, so one
noisy ring reading cannot swing a recommendation.
"""

import json
import time

import numpy as np
import pandas as pd

from analysis import episodes, features
from analysis.room_model import RoomModel, learn, rooms

MODULE = "analysis_human"

# Comfort thresholds. 1000 and 1400 ppm are the conventional indoor-air action
# points (CIBSE / ASHRAE guidance, and the levels used in the cognitive-performance
# literature); they are anchors, not personal findings.
THRESH = {"fresh": 800.0, "warn": 1000.0, "high": 1400.0}
PM25_PURGE = 25.0        # above this, prefer a short purge to a long open window
COLD_C = 8.0             # below this outdoors, a long open window is not realistic
PURGE_MIN = 10
STALE_S = 900            # no indoor reading for this long and the pet admits it

# How long a face pushed by hand from the dashboard outranks the analysis.
#
# It has to beat the whole handover, because the node is not pushed to - it is
# answered. A face written at T sits in the database until the collector's next
# drain() picks it up (up to SCD40_WINDOW_S), and waits there until the node's
# next upload asks for a reply (up to another SCD40_WINDOW_S). So nothing can
# reach the OLED before T+120s on a 60s window.
#
# Nothing used to protect it for any of that time. latest_display() is newest-row
# wins, so the next analysis pass - the five-minute loop, or the "run analysis"
# button a person naturally reaches for when the screen has not changed yet -
# wrote a 'live' row straight over the top. Every one of the twelve faces ever
# pushed was superseded within 34 seconds, which is well inside the two minutes
# the node needs, so the button could not work even once.
TEST_HOLD_S = 180
HORIZONS_S = (1800, 7200)
STRICTNESS_K, STRICTNESS_CLAMP = 0.1, 0.15


def strictness(db, now, days=30):
    """Threshold multiplier from how the body is doing, clamped to +/-15%.

    Below the user's own rolling baseline the multiplier drops, which lowers the CO2
    at which the pet speaks up. The baseline is personal: a rolling median of this
    user's own recovery scores, not a population norm."""
    df = db.read_df("daily_recovery_index", "user", now - days * 86400, now)
    vals = df["value"].astype(float).dropna() if not df.empty else []
    if len(vals) < 5:
        return 1.0, None
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med)))
    if mad <= 0:                       # too few distinct scores for a robust spread
        mad = float(np.std(vals))
    if mad <= 0:
        return 1.0, None
    z = (float(vals.iloc[-1]) - med) / mad
    return float(np.clip(1.0 + STRICTNESS_K * z, 1.0 - STRICTNESS_CLAMP,
                         1.0 + STRICTNESS_CLAMP)), round(z, 2)


# The OLED message line holds 21 characters and scrolls one per second, and the
# node's buffer is 64 bytes, so 40 is the practical ceiling for a line someone will
# actually wait out. Truncating to it silently is how "costs 1.3C" became "costs 1."
# during this rewrite, so _fit complains instead of quietly cutting a number in half.
MSG_MAX = 40


def _fit(msg):
    if len(msg) > MSG_MAX:
        print(f"[{MODULE}] message too long for the display ({len(msg)}>{MSG_MAX}), "
              f"truncated: {msg!r}")
    return msg[:MSG_MAX]


def advice(s):
    """The one short line the pet shows: what to do, and what it costs.

    Every line has to say something a person can act on inside 40 characters, which
    the OLED then scrolls 21 at a time. The old wording failed that twice over. It
    wrote "its cold out" for "it's", and - worse - it appended a bare " 12min -1.3C"
    tail to a message that already contained "purge 10min", so the screen read
    "purge 10min, its cold out 12min -1.3C": two durations meaning entirely
    different things, neither labelled. 10 minutes is how long to hold the window
    open; 12 minutes was how long until the room reaches 800 ppm; -1.3C was the
    temperature price of a ten-minute purge. Nobody could have recovered that.

    So each branch now names its own number in words, and the two never appear
    together. "open wide" is the short full purge; "open a window" is the long one.

    The price has to be the price of the window THIS line is asking for. It used to
    be the cost of a ten-minute purge whatever duration was advised, so "open a
    window for 16min, costs 0.5C" quoted the bill for ten - understating it by more
    the longer the advice ran. Each branch now takes the cost for its own duration.
    """
    clear = s.get("clear_minutes")
    purge_cost = s.get("purge_cost")          # the ten-minute purge
    open_cost = s.get("open_cost")            # holding it open until the room clears

    def price(cost):
        return f", costs {cost:.1f}C" if cost else ""

    # Outdoor air is worse than the indoor problem: let some in, but not for long.
    if s.get("pm25") is not None and s["pm25"] > PM25_PURGE:
        return _fit(f"dirty air outside - open wide {PURGE_MIN}min")

    # Cold enough that a long open window is not a real suggestion.
    if s.get("t_out") is not None and s["t_out"] < COLD_C:
        return _fit(f"cold out - open wide {PURGE_MIN}min{price(purge_cost)}")

    if clear is None:
        return _fit(f"open a window{price(purge_cost)}")
    # clear_minutes is how long an open window needs to reach 800 ppm, so "for
    # 12min" is the literal instruction rather than a second, unrelated duration -
    # and the cost quoted beside it is the cost of holding it open that long.
    return _fit(f"open a window for {clear:.0f}min{price(open_cost)}")


def held_test_face(previous, now):
    """Seconds a hand-pushed face still has, or 0 if the analysis may write.

    Takes the row rather than the database so the rule is testable on its own and
    so the caller reads it only once.
    """
    if previous is None or previous["mode"] != "test":
        return 0
    age = now - previous["ts"]
    if age < 0:
        # The row is stamped after this pass, so the pass is not a live one - it is
        # replaying stored history with an explicit `now`. A face someone pushes
        # today must not suppress the write of a decision dated last week.
        return 0
    left = TEST_HOLD_S - age
    return int(left) if left > 0 else 0


def decide(s):
    """State -> (expression, message, severity). Pure, so it is testable without data."""
    if s.get("stale"):
        return "sad", _fit(f"the {s['room']} sensor has gone quiet"), "info"

    co2 = s["co2"]
    warn = THRESH["warn"] * s.get("strictness", 1.0)
    high = THRESH["high"] * s.get("strictness", 1.0)
    soon = s.get("minutes_to_warn")

    if co2 >= high:
        return "alert", advice(s), "high"
    if co2 >= warn:
        return "concerned", advice(s), "warn"
    if soon is not None and soon <= 30:
        return "concerned", _fit(f"stuffy in {soon:.0f}min - open up soon"), "warn"
    if co2 <= THRESH["fresh"]:
        return "happy", _fit(f"air is good - {co2:.0f}ppm"), "info"
    return "neutral", _fit(f"{co2:.0f}ppm, holding steady"), "info"


def room_state(db, location, model, now, strict):
    """Everything the decision needs about one room, right now."""
    start = now - 6 * 3600
    co2 = features.series(db, "co2_ppm", location, start, now)
    clean = co2.dropna()
    state = {"room": location, "strictness": strict, "stale": True, "learned": model.learned}
    if clean.empty or now - clean.index[-1].timestamp() > STALE_S:
        return state

    latest = float(clean.iloc[-1])
    recent = clean[clean.index >= clean.index[-1] - pd.Timedelta(minutes=45)]
    trend = 0.0
    if recent.size >= 3:
        hours = (recent.index - recent.index[0]).total_seconds().to_numpy() / 3600.0
        trend = float(np.polyfit(hours, recent.to_numpy(float), 1)[0])

    t_in = features.at(features.series(db, "indoor_temp_c", location, start, now), now)
    rh = features.at(features.series(db, "indoor_rh_pct", location, start, now), now)
    t_out = features.at(features.series(db, "outdoor_temp_c", "home", start, now), now)
    pm25 = features.at(features.series(db, "pm2_5", "home", start, now), now)
    occupied = trend > 20.0                       # CO2 climbing means someone is in it
    clear_minutes = model.time_to(THRESH["fresh"], latest, False, ventilated=True)

    state.update({
        "stale": False, "co2": latest, "trend_ppm_h": round(trend, 1), "occupied": occupied,
        "t_in": t_in, "rh": rh, "t_out": t_out, "pm25": pm25,
        "minutes_to_warn": model.time_to(THRESH["warn"] * strict, latest, occupied),
        "minutes_to_high": model.time_to(THRESH["high"] * strict, latest, occupied),
        "clear_minutes": clear_minutes,
        # Two prices, because the advice has two durations to offer and quoting one
        # against the other is how the screen came to understate the cost.
        "purge_cost": model.purge_cost_c(t_in, t_out, PURGE_MIN),
        "open_cost": (None if clear_minutes is None
                      else model.purge_cost_c(t_in, t_out, clear_minutes)),
    })
    return state


def active_room(states, names):
    """Which room the pet should be speaking about.

    This used to be a clock: the bedroom between 23:00 and 07:00, the desk the rest
    of the time. The clock was wrong in both directions. It pointed at an empty
    bedroom whenever a night was spent elsewhere, and it ignored a bedroom that was
    filling up at 22:30 because the hour had not arrived yet.

    The rooms themselves say it better. A room whose CO2 is climbing has someone in
    it, whatever the hour, so an occupied room wins. Two occupied rooms, or none,
    and the worse air wins, because that is the one there is something to say about.
    A room whose sensor has gone silent is passed over unless every room has, in
    which case the pet should be reporting the silence.
    """
    live = [n for n in names if not states[n].get("stale")]
    pool = live or names
    if not pool:
        return None
    occupied = [n for n in pool if states[n].get("occupied")]
    return max(occupied or pool, key=lambda n: states[n].get("co2") or 0.0)


def forecast_rows(model, state, now, prior=None):
    """Forecasts for the fixed horizons, written before the outcome is known.

    The prior is what stops a two-hour forecast assuming you sit still for two hours.
    Without it this over-predicted by more than a thousand ppm, every time, in the
    same direction - and a biased forecast makes the whole learning curve worthless."""
    if state.get("stale"):
        return []
    out = []
    for horizon in HORIZONS_S:
        path = model.forward(state["co2"], horizon / 60.0, state["occupied"],
                             prior=(prior or {}).get("prior"), now=now,
                             persistence_min=(prior or {}).get("persistence_min", 60.0))
        if not path:
            continue
        value = path[-1][1]
        err = model.stderr.get("lambda_sealed")
        spread = abs(value - state["co2"]) * (0.5 if err is None else
                                              min(0.5, 2.0 * err / model.value["lambda_sealed"]))
        out.append({"issued_at": now, "location": state["room"], "metric": "co2_ppm",
                    "target_ts": now + horizon, "horizon_s": horizon, "predicted": value,
                    "lo": round(value - spread, 1), "hi": round(value + spread, 1),
                    "basis": "learned" if model.learned else "default",
                    # The rival forecast, recorded at the same instant from the same
                    # information: assume the room stays where it is. It is written
                    # here rather than reconstructed at scoring time so that it is a
                    # genuine out-of-sample prediction and not a retrospective one.
                    "naive": round(float(state["co2"]), 1)})
    return out


def run(db, now=None, relearn_days=14):
    """One full analysis pass. Returns a summary dict; never raises on thin data.

    Only one at a time per database. This is reachable from two processes - the
    collector's loop and the dashboard's /api/analyse button - and it rewrites
    room_params and decay_events for every room, so two passes overlapping can
    leave either table holding half of each. Skipping is the right answer rather
    than queuing: the next pass is five minutes away and will see newer data.
    """
    with db.advisory_lock("analysis") as got:
        if not got:
            return {"skipped": f"another analysis pass is running "
                                f"({db.lock_holder('analysis')})",
                    "scored": 0, "fits": {}, "decision": None}
        return _run(db, now=now, relearn_days=relearn_days)


def _run(db, now=None, relearn_days=14):
    now = int(time.time()) if now is None else int(now)
    t0 = time.time()
    scored = db.score_due(now)
    strict, recovery_z = strictness(db, now)
    names = rooms(db)
    out = {"scored": scored, "strictness": round(strict, 3),
           "recovery_z": recovery_z, "rooms": {}, "fits": {}}

    models, states = {}, {}
    for name in names:
        out["fits"][name] = learn(db, name, relearn_days, now)
        models[name] = RoomModel(db, name)
        states[name] = room_state(db, name, models[name], now, strict)
        profile = features.occupancy_prior(db, name, now - relearn_days * 86400, now)
        states[name]["has_prior"] = profile is not None
        out["rooms"][name] = states[name]
        db.add_predictions(forecast_rows(models[name], states[name], now, profile))

    # The ground-truth loop. This used to hang off the dashboard's button alone,
    # which meant detection happened only when somebody happened to open a web page
    # and click - and the pass that re-estimates everything from labels ran five
    # minutes apart regardless. Detection belongs here, after the re-fit, because the
    # thresholds it uses are the parameters the loop above just measured.
    #
    # It is wrapped because this function's contract is that it never raises on thin
    # data: a detector failing is worth recording, not worth losing the display and
    # the forecast over.
    try:
        window = episodes.lookback_days(db, now)
        kept, found = episodes.detect(db, days=window, now=now)
        out["episodes"] = {"kept": kept, "found": found,
                           "window_days": round(window, 2)}
    except Exception as exc:                                  # noqa: BLE001
        out["episodes"] = {"error": f"{type(exc).__name__}: {exc}"}

    focus = active_room(states, names)
    if focus is None:
        db.log_analysis_run(MODULE, t0, (time.time() - t0) * 1000, "ok", 0, "no rooms yet")
        return out

    state = states[focus]
    expression, message, severity = decide(state)
    out["decision"] = {"room": focus, "expression": expression, "message": message,
                       "severity": severity, "basis": models[focus].describe()}

    previous = db.latest_display()
    held = held_test_face(previous, now)
    if held:
        # A person is standing in front of the node waiting to see something. The
        # analysis keeps its conclusion in the returned summary either way, so
        # nothing is lost by letting the screen finish showing what it was told.
        out["display_held"] = held
    elif previous is None or previous["expression"] != expression or previous["message"] != message:
        db.set_display(expression, message, task=f"{focus}:{severity}", mode="live")
        out["display_changed"] = True

    n_events = 0
    if severity in ("warn", "high") and not state.get("stale"):
        hour = now - now % 3600
        evidence = json.dumps({k: v for k, v in state.items()
                               if not isinstance(v, (list, dict))})
        with db.conn() as c:
            cur = c.execute("INSERT OR IGNORE INTO events (event_type,dedupe_key,detected_at,"
                            "event_start,severity,confidence,location,evidence) "
                            "VALUES (?,?,?,?,?,?,?,?)",
                            ("indoor_co2", f"{focus}:{hour}", now, hour, severity,
                             0.9 if models[focus].learned else 0.6, focus, evidence))
            n_events = cur.rowcount if cur.rowcount > 0 else 0
    db.log_analysis_run(MODULE, t0, (time.time() - t0) * 1000, "ok", n_events,
                        f"{focus}:{expression}")
    return out


def night_associations(db, days=60):
    """Overnight CO2 exposure against the next morning's recovery and HRV.

    Deliberately exploratory. With a few dozen nights only a strong rank correlation
    (|rho| above roughly 0.45) is detectable at all, so the result is reported with n
    and a bootstrap interval and is never allowed to drive a recommendation."""
    from scipy import stats

    now = int(time.time())
    nights = features.night_windows(db, now - days * 86400, now)
    co2 = features.series(db, "co2_ppm", "bedroom", now - days * 86400, now)
    out = {"nights": 0, "results": {}}
    if co2.dropna().empty or not nights:
        return out

    exposure, labels = [], []
    for start, end, day in nights:
        seg = co2.loc[pd.Timestamp(start, unit="s", tz="UTC"):
                      pd.Timestamp(end, unit="s", tz="UTC")].dropna()
        if seg.size < 12:
            continue
        exposure.append(float(seg.mean()))
        labels.append(day)
    out["nights"] = len(exposure)
    if len(exposure) < 6:
        return out

    with db.conn() as c:
        for metric in ("daily_recovery_index", "daily_sleep_hrv_ms"):
            pairs = []
            for value, day in zip(exposure, labels):
                row = c.execute("SELECT value FROM observations WHERE metric=? AND location='user'"
                                " AND DATE(ts,'unixepoch')=? LIMIT 1", (metric, day)).fetchone()
                if row and row["value"] is not None:
                    pairs.append((value, float(row["value"])))
            if len(pairs) < 6:
                continue
            xs, ys = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
            rho, p = stats.spearmanr(xs, ys)
            rng = np.random.default_rng(0)        # fixed seed: the interval is reproducible
            boot = []
            for _ in range(1000):
                pick = rng.integers(0, len(xs), len(xs))
                boot.append(stats.spearmanr(xs[pick], ys[pick])[0])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            out["results"][metric] = {"n": len(pairs), "rho": round(float(rho), 3),
                                      "p": round(float(p), 4),
                                      "ci95": [round(float(lo), 3), round(float(hi), 3)],
                                      "note": "exploratory; underpowered below |rho|~0.45"}
    return out
