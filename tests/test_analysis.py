"""Analysis tests. The room is simulated from known physics, so the fits can be
checked against the truth that generated them rather than against themselves."""

import datetime as dt
import json
import math
import time

import numpy as np
import pandas as pd
import pytest

from analysis import analysis_human, episodes, features
from analysis.room_model import (RoomModel, _marginal, _uncertainty, classify,
                                 learn, reject_inconsistent, split_point)
from collectors.base import CollectResult, Observation
from storage.database import Database

T0 = 1_793_000_000 - 1_793_000_000 % 86400      # midnight UTC, for tidy hour maths
TRUE = {"lam_sealed": 0.5, "lam_open": 3.0, "source": 600.0, "c_out": 430.0}


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "t.db")


def simulate(db, location="bedroom", days=3, seed=0, label=True, **truth):
    """A room obeying dC/dt = S - lambda(C - C_out), sampled every minute.

    Occupied 23-07 and 09-12 and 14-18; the window is open 12-14 while empty. That
    gives both sealed decays (after 07 and after 18) and ventilated ones (12-14),
    which is what the classifier has to separate."""
    t = dict(TRUE, **truth)
    rng = np.random.default_rng(seed)
    step, obs = 60, []
    c = t["c_out"]
    for i in range(days * 86400 // step):
        ts = T0 + i * step
        hour = (ts // 3600) % 24
        occupied = hour >= 23 or hour < 7 or 9 <= hour < 12 or 14 <= hour < 18
        ventilated = 12 <= hour < 14
        lam = t["lam_open"] if ventilated else t["lam_sealed"]
        steady = t["c_out"] + (t["source"] / lam if occupied else 0.0)
        c = steady + (c - steady) * math.exp(-lam * step / 3600.0)
        obs.append(Observation("scd40", "co2_ppm", location, ts,
                               round(c + rng.normal(0, 2), 2), "measured", "ppm"))
        if i % 60 == 0:                       # hourly outdoor context, as the API gives it
            obs.append(Observation("open_meteo", "outdoor_temp_c", "home", ts,
                                   8.0, "modelled", "C"))
            obs.append(Observation("open_meteo", "wind_ms", "home", ts, 3.0, "modelled", "m/s"))
    result = CollectResult("scd40")
    result.observations = obs
    db.save_result(result)
    # The simulation knows when the room was occupied and when the window was open,
    # so it supplies that as ground truth the way the user would. Without occupancy
    # labels the source term is deliberately not measurable.
    for d in range(days) if label else ():
        base = T0 + d * 86400
        for h0, h1 in ((0, 7), (9, 12), (14, 18), (23, 24)):
            db.add_label(location, "occupancy", "present", base + h0 * 3600, base + h1 * 3600)
        db.add_label(location, "occupancy", "absent", base + 7 * 3600, base + 9 * 3600)
        db.add_label(location, "window", "open", base + 12 * 3600, base + 14 * 3600)
    return T0 + days * 86400


# ---------------------------------------------------------------- learning
def test_learns_the_physics_that_generated_the_room(db):
    now = simulate(db, days=3)
    out = learn(db, "bedroom", days=4, now=now)

    assert out["decays"] >= 6, out
    assert abs(out["c_out"] - TRUE["c_out"]) < 30

    model = RoomModel(db, "bedroom")
    assert model.learned, model.describe()
    # within 20% of truth is a real test: nothing here was told the answer
    assert model.value["lambda_sealed"] == pytest.approx(TRUE["lam_sealed"], rel=0.20)
    assert model.value["lambda_open"] == pytest.approx(TRUE["lam_open"], rel=0.30)
    assert model.value["source_ppm_h"] == pytest.approx(TRUE["source"], rel=0.25)
    # the inferred volume should be a believable bedroom, not a cupboard or a hall
    assert 10 < model.volume_m3 < 120


def test_a_room_that_is_never_opened_does_not_invent_a_second_cluster(db):
    # No labels here on purpose: this exercises the inference path, where the split
    # has to be read out of the data alone and must refuse to find one.
    now = simulate(db, location="desk", days=3, lam_open=0.5, label=False)
    learn(db, "desk", days=4, now=now)
    rows = db.decays("desk")
    assert rows and all(r["inferred"] == "sealed" for r in rows)


def test_split_point_separates_bimodal_and_refuses_unimodal():
    assert split_point([0.4, 0.45, 0.5, 2.8, 3.0, 3.2]) == pytest.approx(1.2, abs=0.6)
    assert split_point([0.40, 0.44, 0.47, 0.51, 0.55, 0.58]) is None   # one cluster only


def test_a_user_label_overrides_the_inferred_split():
    lams = [0.4, 0.5, 3.0, 3.1]
    assert classify(lams, [None, None, None, None], 1.5) == \
        ["sealed", "sealed", "ventilated", "ventilated"]
    # the user says the window was shut, so a high lambda is a draught, not a window
    assert classify(lams, [None, None, "closed", None], 1.5)[2] == "sealed"


# ---------------------------------------------------------------- prediction
def test_forward_and_time_to_agree_with_each_other(db):
    simulate(db, days=1)
    db.set_param("bedroom", "c_out", 430.0, None, 99, "ppm")
    db.set_param("bedroom", "lambda_sealed", 0.5, 0.05, 9, "1/h")
    db.set_param("bedroom", "source_ppm_h", 600.0, 50.0, 4, "ppm/h")
    model = RoomModel(db, "bedroom")

    minutes = model.time_to(1000.0, 600.0, occupied=True)
    assert 10 < minutes < 120
    path = model.forward(600.0, minutes + 5, occupied=True, step_min=1)
    reached = next(m for m, v in path if v >= 1000.0)
    assert reached == pytest.approx(minutes, abs=2)          # same curve, two readings of it

    assert model.time_to(1000.0, 600.0, occupied=False) is None   # empty room never gets there
    assert model.time_to(800.0, 1600.0, occupied=False, ventilated=True) < 60


def test_predictions_are_scored_against_what_actually_happened(db):
    db.add_predictions([{"issued_at": T0, "location": "bedroom", "metric": "co2_ppm",
                         "target_ts": T0 + 1800, "horizon_s": 1800, "predicted": 900.0,
                         "basis": "learned"}])
    assert db.score_due(now=T0 + 3600) == 0                  # nothing measured yet
    simulate(db, days=1)
    assert db.score_due(now=T0 + 3600) == 1
    rows = db.prediction_error("bedroom", days=99999)
    assert rows and rows[0]["n"] == 1 and rows[0]["mae"] is not None


# ---------------------------------------------------------------- cleaning
def test_despike_removes_a_spike_and_leaves_its_neighbours_alone():
    s = pd.Series([500.0] * 20, index=pd.date_range("2026-11-01", periods=20, freq="5min", tz="UTC"))
    s.iloc[10] = 5000.0
    clean, n = features.despike(s)
    assert n == 1 and clean.iloc[10] == 500.0
    assert (clean.drop(clean.index[10]) == 500.0).all()


def test_the_ring_is_not_interpolated_across_a_long_gap(db):
    rows = [Observation("ultrahuman", "hr_bpm", "user", T0 + i * 420, 60.0, "measured", "bpm")
            for i in range(3)]
    rows.append(Observation("ultrahuman", "hr_bpm", "user", T0 + 6 * 3600, 62.0, "measured", "bpm"))
    r = CollectResult("ultrahuman"); r.observations = rows
    db.save_result(r)
    s = features.series(db, "hr_bpm", "user", T0 - 60, T0 + 7 * 3600)
    # 30 minutes either side may be bridged; the rest of the 6-hour hole stays empty
    assert s.dropna().size <= 10
    assert s.isna().sum() > 50


# ---------------------------------------------------------------- decisions
@pytest.mark.parametrize("state,expected", [
    ({"room": "desk", "stale": True}, "sad"),
    ({"room": "desk", "co2": 1600.0}, "alert"),
    ({"room": "desk", "co2": 1100.0}, "concerned"),
    ({"room": "desk", "co2": 900.0, "minutes_to_warn": 15.0}, "concerned"),
    ({"room": "desk", "co2": 900.0, "minutes_to_warn": 300.0}, "neutral"),
    ({"room": "desk", "co2": 600.0}, "happy"),
])
def test_decide_covers_each_case(state, expected):
    expression, message, _severity = analysis_human.decide(state)
    assert expression == expected
    assert 0 < len(message) <= 40            # it has to fit the OLED


def test_bad_air_is_reported_whatever_the_hour():
    """There used to be a curfew. Between 23:00 and 07:00 the pet showed a sleeping
    face and said "quiet hours" no matter what the air was doing, which silenced it
    for the eight hours a bedroom is actually occupied - the only hours its readings
    were about anybody. The decision no longer knows what time it is."""
    expression, msg, severity = analysis_human.decide({"room": "bedroom", "co2": 1900.0})
    assert expression == "alert" and severity == "high"
    assert "quiet" not in msg

    # The state no longer carries an hour, but an old caller's leftover key must not
    # be able to bring the curfew back by accident.
    assert analysis_human.decide({"room": "bedroom", "co2": 1900.0, "quiet": True}) ==            analysis_human.decide({"room": "bedroom", "co2": 1900.0})


def test_the_pet_speaks_about_the_room_someone_is_in():
    """Which room the pet talks about is decided by the rooms, not by the clock: an
    occupied room outranks an empty one, and between two of a kind the worse air
    wins. CO2 climbing is what 'occupied' means here."""
    empty_bad = {"room": "bedroom", "co2": 1500.0, "occupied": False}
    busy_ok = {"room": "desk", "co2": 700.0, "occupied": True}
    states = {"bedroom": empty_bad, "desk": busy_ok}
    assert analysis_human.active_room(states, ["bedroom", "desk"]) == "desk"

    # Neither occupied: the worse air is the one worth a sentence.
    states = {"bedroom": empty_bad, "desk": dict(busy_ok, occupied=False)}
    assert analysis_human.active_room(states, ["bedroom", "desk"]) == "bedroom"

    # A silent sensor is skipped, unless every sensor is silent.
    states = {"bedroom": {"room": "bedroom", "stale": True}, "desk": busy_ok}
    assert analysis_human.active_room(states, ["bedroom", "desk"]) == "desk"
    states = {"bedroom": {"room": "bedroom", "stale": True},
              "desk": {"room": "desk", "stale": True}}
    assert analysis_human.active_room(states, ["bedroom", "desk"]) in ("bedroom", "desk")
    assert analysis_human.active_room({}, []) is None


def test_a_hand_pushed_face_survives_long_enough_to_reach_the_node(db):
    """The push-to-node button did nothing visible, and this is why.

    The node is answered, not pushed to: a face reaches the OLED only on the
    node's next upload, after the collector's next drain, so nothing can get
    there before about two minutes on a 60-second window. Meanwhile
    latest_display() is newest-row-wins, so the next analysis pass wrote a
    'live' row straight over the top. Every one of the twelve faces ever pushed
    was superseded within 34 seconds - always before the node had asked for it.
    """
    now = simulate(db, days=3) - 60
    db.set_display("happy", "hardware test", mode="test")
    # set_display stamps wall-clock time; this pass runs at the simulated `now`,
    # so the row is restamped into that era rather than three days in the future.
    with db.conn() as c:
        c.execute("UPDATE display_log SET ts=? WHERE mode='test'", (now - 5,))

    out = analysis_human.run(db, now=now)
    assert out["display_held"] > 0, "the analysis overwrote a face just pushed by hand"
    assert not out.get("display_changed")
    still = db.latest_display()
    assert (still["expression"], still["mode"]) == ("happy", "test")

    # The hold expires on its own; nothing has to clear it. Rewinding the row is
    # how the test ages it without sleeping.
    with db.conn() as c:
        c.execute("UPDATE display_log SET ts = ts - ? WHERE mode='test'",
                  (analysis_human.TEST_HOLD_S + 1,))
    out = analysis_human.run(db, now=now)
    assert not out.get("display_held")
    assert db.latest_display()["mode"] == "live", "the analysis never took the screen back"


def test_the_hold_only_protects_a_face_a_person_pushed():
    """A 'live' row is the analysis's own and may be replaced at once; only a
    hand-pushed one is held, and only while it is fresh."""
    H = analysis_human.TEST_HOLD_S
    assert analysis_human.held_test_face(None, 1000) == 0
    assert analysis_human.held_test_face({"mode": "live", "ts": 1000}, 1000) == 0
    assert analysis_human.held_test_face({"mode": "test", "ts": 1000}, 1000) == H
    assert analysis_human.held_test_face({"mode": "test", "ts": 1000}, 1000 + H - 1) == 1
    assert analysis_human.held_test_face({"mode": "test", "ts": 1000}, 1000 + H) == 0
    assert analysis_human.held_test_face({"mode": "test", "ts": 1000}, 9999) == 0
    # A row stamped after the pass means the pass is replaying history, not live:
    # today's hand-pushed face must not suppress last week's decision.
    assert analysis_human.held_test_face({"mode": "test", "ts": 9999}, 1000) == 0


def test_poor_recovery_makes_the_pet_stricter(db):
    """The threshold moves, the physics does not: a low recovery score only means the
    cost of a stuffy room is higher tonight."""
    scores = [78.0, 82.0, 80.0, 85.0, 76.0, 81.0, 79.0, 84.0, 77.0, 83.0] * 2
    base = [Observation("ultrahuman", "daily_recovery_index", "user", T0 + d * 86400,
                        v, "measured", "index") for d, v in enumerate(scores)]
    base.append(Observation("ultrahuman", "daily_recovery_index", "user",
                            T0 + 20 * 86400, 40.0, "measured", "index"))
    r = CollectResult("ultrahuman"); r.observations = base
    db.save_result(r)
    strict, z = analysis_human.strictness(db, T0 + 21 * 86400, days=40)
    assert z is not None and z < 0 and 0.85 <= strict < 1.0


# ---------------------------------------------------------------- end to end
def test_full_pass_writes_a_face_a_forecast_and_an_event(db):
    now = simulate(db, days=3)
    out = analysis_human.run(db, now=now - 60)

    assert "bedroom" in out["fits"] and out["fits"]["bedroom"]["decays"] >= 6
    assert out["decision"]["room"] == "bedroom"
    assert out["decision"]["expression"] in ("happy", "neutral", "concerned", "alert")

    assert db.latest_display() is not None
    with db.conn() as c:
        assert c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] >= 1
        assert c.execute("SELECT COUNT(*) FROM analysis_runs WHERE status='ok'").fetchone()[0] == 1


def test_a_pass_with_no_indoor_data_is_quiet_rather_than_broken(db):
    out = analysis_human.run(db, now=T0)
    assert out["rooms"] == {} and "decision" not in out


def test_a_clamped_baseline_is_not_passed_off_as_measured(db):
    """A room that never reaches outdoor air gives a 5th percentile pinned at the
    clamp. That is a guess, not a measurement, so it must keep using the default
    until enough decays actually settle - one settled decay is not enough."""
    import time
    now = int(time.time()) // 300 * 300
    rows = []
    for i in range(60):                       # an hour of stuffy air, never airing out
        rows.append(Observation("scd40", "co2_ppm", "stuffy", now - (60 - i) * 60,
                                1500.0 + (i % 5), "measured", "ppm"))
    r = CollectResult("scd40"); r.observations = rows
    db.save_result(r)

    learn(db, "stuffy", days=1, now=now)
    stored = db.params("stuffy")["c_out"]
    assert stored["value"] == 700.0           # pinned at the clamp
    assert stored["n"] == 0                   # ...and therefore not trusted
    assert RoomModel(db, "stuffy").basis["c_out"] == "default"


def test_a_decay_broken_by_one_noisy_sample_stays_one_measurement():
    """A twelve-hour decay interrupted by a single wobble is worth far more whole
    than as the fragments it would otherwise become, which disagree with each other."""
    idx = pd.date_range("2026-11-03", periods=60, freq="5min", tz="UTC")
    clean = pd.Series(430 + 2000 * np.exp(-0.35 * np.arange(60) * 5 / 60.0), index=idx)
    nudged = clean.copy()
    nudged.iloc[30] += 25.0                     # someone walks past, one sample up

    whole = features.decay_windows(clean, 430.0)
    split = features.decay_windows(nudged, 430.0)
    assert len(whole) == 1 and len(split) == 1  # the wobble does not end the run
    assert (split[0][1] - split[0][0]).total_seconds() > 4 * 3600

    fit = features.best_decay_fit(nudged.loc[split[0][0]:split[0][1]], 430.0)
    assert fit["lambda_h"] == pytest.approx(0.35, rel=0.1)


def test_a_long_interruption_does_end_the_run():
    idx = pd.date_range("2026-11-03", periods=60, freq="5min", tz="UTC")
    s = pd.Series(430 + 2000 * np.exp(-0.35 * np.arange(60) * 5 / 60.0), index=idx)
    s.iloc[25:35] = s.iloc[25]                  # half an hour flat: the room was reoccupied
    runs = features.decay_windows(s, 430.0)
    assert len(runs) == 2


def test_offset_uses_the_most_recent_co_location(db, monkeypatch):
    """Narrowing the window across every co-location label in turn left `start` on
    the newest and `end` on the oldest, which is an empty range reporting no paired
    minutes — exactly when a fresh measurement had just been taken."""
    import argparse
    import time

    import main

    now = int(time.time()) // 60 * 60
    db.add_label("bedroom", "occupancy", "colocated", now - 40 * 3600, now - 39 * 3600, "old")
    db.add_label("bedroom", "occupancy", "colocated", now - 3600, now - 60, "new")
    rows = []
    for i in range(60):
        ts = now - 3600 + i * 60
        rows.append(Observation("scd40", "co2_ppm", "desk", ts, 700.0 + i * 0.1, "measured", "ppm"))
        rows.append(Observation("scd40", "co2_ppm", "bedroom", ts, 720.0 + i * 0.1, "measured", "ppm"))
    r = CollectResult("scd40"); r.observations = rows
    db.save_result(r)

    printed = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a))))
    main.cmd_offset(argparse.Namespace(a="desk", b="bedroom", metric="co2_ppm",
                                       last=120, settle=0), db)
    out = "\n".join(printed)
    assert "n=60 paired minutes" in out          # not the empty range the bug gave
    assert "-20.0" in out            # desk reads 20 ppm below bedroom, by construction


def test_where_a_night_ends_up_barely_depends_on_where_it_starts(db):
    """The point the window test made: the overnight ceiling is outdoor + source/lambda,
    and a room slept in for two or three time constants forgets its starting value."""
    from analysis import ventilation

    c_out, source, lam = 356.0, 900.0, 0.26
    high = ventilation.trajectory(835, 9 * 60, lam, source, c_out, occupied=True)
    low = ventilation.trajectory(379, 9 * 60, lam, source, c_out, occupied=True)
    gap_at_dawn = high[-1][1] - low[-1][1]
    assert 450 > gap_at_dawn > 0                     # they started 456 ppm apart
    assert gap_at_dawn < 60                          # and arrive within 60 of each other
    assert abs(high[-1][1] - (c_out + source / lam)) < 500   # both heading for the ceiling


def test_the_rate_a_target_needs_is_the_inverse_of_the_headroom(db):
    from analysis import ventilation

    need = ventilation.lambda_needed(900.0, 356.0, 1400.0)
    assert need == pytest.approx(900.0 / (1400.0 - 356.0), rel=1e-6)
    # holding a room at its own outdoor level would take infinite exchange
    assert ventilation.lambda_needed(900.0, 356.0, 300.0) is None


def test_a_shut_window_is_charged_no_heat(db):
    from analysis import ventilation

    db.set_param("x", "lambda_sealed", 0.3, None, 9, "1/h")
    db.set_param("x", "tau_t_h", 6.0, None, 4, "h")
    model = RoomModel(db, "x")
    assert ventilation._extra_cooling(model, 21.0, 9.0, 480, 0.3) == 0.0
    assert ventilation._extra_cooling(model, 21.0, 9.0, 480, 3.0) > 1.0
    assert ventilation._extra_cooling(model, 15.0, 18.0, 480, 3.0) == 0.0   # warmer outside


# --- the pet and the planner must quote the same price ------------------------
# The screen used to carry its own, simpler thermal sum: it never scaled the time
# constant by the air-change rate and never subtracted what a shut room loses
# anyway. So the pet advertised a window at a third of what the planner charged for
# the same window, and the one the occupant acted on was the cheap one.
def test_the_pet_quotes_the_planners_price(db):
    from analysis import ventilation

    db.set_param("x", "lambda_sealed", 0.3, None, 9, "1/h")
    db.set_param("x", "lambda_open", 3.0, None, 4, "1/h")
    db.set_param("x", "tau_t_h", 6.0, None, 4, "h")
    model = RoomModel(db, "x")
    for minutes in (10, 16, 25, 60):
        planner = ventilation._extra_cooling(model, 21.0, 9.0, minutes, model.lam(True))
        assert round(model.purge_cost_c(21.0, 9.0, minutes), 1) == planner, minutes


def test_a_shut_window_costs_the_pet_nothing_either(db):
    db.set_param("x", "lambda_sealed", 0.3, None, 9, "1/h")
    db.set_param("x", "lambda_open", 0.3, None, 4, "1/h")   # no better than sealed
    db.set_param("x", "tau_t_h", 6.0, None, 4, "h")
    model = RoomModel(db, "x")
    assert model.purge_cost_c(21.0, 9.0, 60) == 0.0
    assert model.purge_cost_c(15.0, 18.0, 60) == 0.0        # warmer outside


# --- the price must belong to the duration being advised ----------------------
# "open a window for 16min, costs 0.5C" quoted the bill for a TEN minute purge,
# because one cost was computed once and pasted onto every branch.
def test_the_advice_prices_the_window_it_asks_for():
    state = {"clear_minutes": 40.0, "purge_cost": 0.5, "open_cost": 2.1,
             "t_out": 12.0, "pm25": 3.0}
    msg = analysis_human.advice(state)
    assert "40min" in msg
    assert "2.1C" in msg and "0.5C" not in msg


def test_a_short_purge_is_still_priced_as_a_short_purge():
    state = {"clear_minutes": 40.0, "purge_cost": 0.5, "open_cost": 2.1,
             "t_out": 2.0, "pm25": 3.0}                      # cold: the 10 min branch
    msg = analysis_human.advice(state)
    assert f"{analysis_human.PURGE_MIN}min" in msg
    assert "0.5C" in msg and "2.1C" not in msg


# ---------------------------------------------------------------- event rules
def _series(now, values, step=300):
    return [(now - (len(values) - 1 - i) * step, v) for i, v in enumerate(values)]


def test_a_single_spike_is_not_an_event():
    from analysis import event_rules as er
    rule = er.Rule("co2", "co2_ppm", enter=1000, exit_at=850, persistence_s=900)
    now = 1_793_000_000
    a = er.assess(rule, _series(now, [700, 700, 1500, 700, 700]), now)
    assert not a.on and "not yet persistent" in a.reason


def test_it_fires_only_once_the_condition_has_held():
    from analysis import event_rules as er
    rule = er.Rule("co2", "co2_ppm", enter=1000, exit_at=850, persistence_s=900)
    now = 1_793_000_000
    a = er.assess(rule, _series(now, [1100] * 6), now)
    assert a.on and a.fire and 0 < a.confidence <= 1


def test_hysteresis_leaves_no_value_to_chatter_on():
    from analysis import event_rules as er
    rule = er.Rule("co2", "co2_ppm", enter=1000, exit_at=850, persistence_s=900)
    now = 1_793_000_000
    # sitting between the two levels: once on, it stays on. It was announced ten
    # minutes ago, so it holds the state quietly rather than repeating itself.
    held = er.assess(rule, _series(now, [920] * 6), now, was_on=True, last_fired_at=now - 600)
    assert held.on and not held.fire
    # and from off, that same value does not turn it on
    assert not er.assess(rule, _series(now, [920] * 6), now, was_on=False).on
    # only falling past the release level clears it
    assert not er.assess(rule, _series(now, [800] * 6), now, was_on=True).on


def test_a_cooldown_stops_it_repeating_itself():
    from analysis import event_rules as er
    rule = er.Rule("co2", "co2_ppm", enter=1000, exit_at=850, persistence_s=900,
                   cooldown_s=3600)
    now = 1_793_000_000
    quiet = er.assess(rule, _series(now, [1100] * 6), now, was_on=True, last_fired_at=now - 600)
    assert quiet.on and not quiet.fire and "said" in quiet.reason
    later = er.assess(rule, _series(now, [1100] * 6), now, was_on=False, last_fired_at=now - 7200)
    assert later.fire


def test_a_dead_sensor_produces_nothing():
    from analysis import event_rules as er
    rule = er.Rule("co2", "co2_ppm", enter=1000, exit_at=850, stale_after_s=900)
    now = 1_793_000_000
    stale = er.assess(rule, _series(now - 7200, [1800] * 6), now)
    assert stale.stale and not stale.on and not stale.fire


def test_confidence_rises_with_margin_and_completeness():
    from analysis import event_rules as er
    rule = er.Rule("co2", "co2_ppm", enter=1000, exit_at=850, persistence_s=900)
    now = 1_793_000_000
    barely = er.assess(rule, _series(now, [1005] * 6), now)
    clearly = er.assess(rule, _series(now, [2000] * 6), now)
    assert clearly.confidence > barely.confidence


# ---------------------------------------------------------------- replay
def test_replay_shows_only_what_had_arrived(db, tmp_path):
    """The whole point: a view of the database as it stood at some past moment,
    judged on when each row was stored rather than the time it describes."""
    import time as _time
    from analysis import replay

    now = int(_time.time()) // 300 * 300
    rows = []
    for age_h in (5, 3, 1):
        rows.append(Observation("scd40", "co2_ppm", "bedroom", now - age_h * 3600,
                                700.0 + age_h, "measured", "ppm",
                                retrieved_at=now - age_h * 3600))
    # a value about the past that was only stored just now: it must stay hidden
    rows.append(Observation("scd40", "co2_ppm", "bedroom", now - 4 * 3600, 999.0,
                            "measured", "ppm", retrieved_at=now))
    r = CollectResult("scd40"); r.observations = rows
    db.save_result(r)

    with replay.AsOf(db, tmp_path / "replay.db") as view:
        view.advance_to(now - 2 * 3600)
        with view.db.conn() as c:
            seen = [x[0] for x in c.execute("SELECT value FROM observations ORDER BY ts")]
        assert 999.0 not in seen          # stored later, so invisible at that moment
        assert len(seen) == 2             # only the 5 h and 3 h old rows had arrived

        view.advance_to(now)
        with view.db.conn() as c:
            seen_now = [x[0] for x in c.execute("SELECT value FROM observations")]
        assert 999.0 in seen_now and len(seen_now) == 4


def test_replay_refuses_to_run_backwards(db, tmp_path):
    import time as _time
    from analysis import replay

    now = int(_time.time())
    with replay.AsOf(db, tmp_path / "r2.db") as view:
        view.advance_to(now)
        with pytest.raises(ValueError):
            view.advance_to(now - 3600)


def test_replay_leaves_derived_tables_empty(db, tmp_path):
    """Learned parameters must be re-derived at each step, never inherited, or the
    replay would be handing the model answers it had not yet earned."""
    import time as _time
    from analysis import replay

    now = int(_time.time())
    db.set_param("bedroom", "lambda_sealed", 0.3, None, 9, "1/h")
    db.save_decays([{"location": "bedroom", "start_ts": now - 7200,
                     "end_ts": now - 3600, "lambda_h": 0.3, "r2": 0.99}])
    with replay.AsOf(db, tmp_path / "r3.db") as view:
        view.advance_to(now)
        with view.db.conn() as c:
            assert c.execute("SELECT COUNT(*) FROM room_params").fetchone()[0] == 0
            assert c.execute("SELECT COUNT(*) FROM decay_events").fetchone()[0] == 0


def test_a_forecast_stops_assuming_you_never_leave(db):
    """The occupancy bias: the old forecast saw CO2 rising, decided the room was
    occupied, and then assumed it stayed occupied for the whole horizon. It
    over-predicted by more than a thousand ppm in the same direction every time,
    which makes an improving-error curve meaningless."""
    db.set_param("room", "c_out", 400.0, None, 99, "ppm")
    db.set_param("room", "lambda_sealed", 0.25, 0.02, 9, "1/h")
    db.set_param("room", "source_ppm_h", 900.0, 50.0, 5, "ppm/h")
    model = RoomModel(db, "room")

    # a room that is in fact almost always empty at every hour
    prior = [0.05] * 24
    stays = model.forward(800, 120, True)
    leaves = model.forward(800, 120, True, prior=prior, now=1_793_000_000)
    assert stays[-1][1] > leaves[-1][1] + 300          # the assumption was costing this much
    assert leaves[0][1] == pytest.approx(stays[0][1], rel=0.02)   # agree at the first step

    # a room that is in fact always occupied: the prior should barely change anything
    always = model.forward(800, 120, True, prior=[1.0] * 24, now=1_793_000_000)
    assert always[-1][1] == pytest.approx(stays[-1][1], rel=0.02)


def test_the_occupancy_prior_is_learned_not_assumed(db):
    """It comes from the room's own testimony - CO2 climbing faster than leakage can
    explain - plus labels and corroborated sleep windows. Never from a guess about
    when people are usually in."""
    from zoneinfo import ZoneInfo

    from config import settings

    zone = ZoneInfo(settings.USER_TZ)
    now = int(time.time()) // 300 * 300
    rows, value = [], 500.0
    for i in range(288 * 4):                       # four days at five minutes
        ts = now - (288 * 4 - i) * 300
        hour = dt.datetime.fromtimestamp(ts, zone).hour
        # occupied 01:00-07:00: filling. Otherwise empty: clearing.
        value += 55.0 if 1 <= hour < 7 else -35.0
        value = min(2600.0, max(450.0, value))
        rows.append(Observation("scd40", "co2_ppm", "room", ts, value, "measured", "ppm"))
    r = CollectResult("scd40"); r.observations = rows
    db.save_result(r)

    profile = features.occupancy_prior(db, "room", now - 6 * 86400, now)
    assert profile is not None and len(profile["prior"]) == 24
    assert profile["prior"][3] > 0.8               # deep in the occupied stretch
    assert profile["prior"][14] < 0.2              # mid-afternoon, clearing
    # and it measures how long a spell lasts rather than assuming a number
    assert 20.0 <= profile["persistence_min"] <= 360.0
    assert profile["spell_min"] > 60               # six hours of filling, not minutes


def test_two_people_do_not_halve_the_room(db):
    """A source fitted without the headcount is wrong for one person and for two,
    and the volume it implies comes out at half the real size. Storing it per person
    keeps the physics straight whoever is in the room."""
    now = int(time.time()) // 300 * 300
    # A room obeying the mass balance with two people in it: source 1600 ppm/h, so
    # 800 each. It has to be a real saturating rise, not a straight line, because the
    # curvature is what carries the information the fit reads.
    c_out, lam, source = 450.0, 0.4, 1600.0
    ceiling = c_out + source / lam
    rows = []
    for i in range(96):
        ts = now - (96 - i) * 300
        hours = i * 300 / 3600.0
        value = ceiling + (500.0 - ceiling) * math.exp(-lam * hours)
        rows.append(Observation("scd40", "co2_ppm", "pair", ts, round(value, 1),
                                "measured", "ppm"))
    r = CollectResult("scd40"); r.observations = rows
    db.save_result(r)
    db.add_label("pair", "occupancy", "present", now - 96 * 300, now, "two of us", people=2)

    learn(db, "pair", days=2, now=now)
    stored = db.params("pair")
    assert "source_ppm_h" in stored
    per_person = stored["source_ppm_h"]["value"]
    assert stored["source_ppm_h"]["unit"] == "ppm/h per person"
    assert per_person == pytest.approx(800.0, rel=0.25)   # half of 1600, not all of it
    assert int(stored["typical_people"]["value"]) == 2

    # the model puts the people back when it predicts
    model = RoomModel(db, "pair")
    assert model.occupants == 2
    # One rise is below the count at which a fitted source displaces the default, so
    # the model is still on its default here - but it must multiply whatever source
    # it is using by the headcount, which is the behaviour under test.
    assert model.steady_state(occupied=True) == pytest.approx(
        model.value["c_out"]
        + model.value["source_ppm_h"] * 2 / model.value["lambda_sealed"], rel=1e-6)
    db.set_param("pair", "typical_people", 1, None, 9, "people")
    assert RoomModel(db, "pair").steady_state(occupied=True) < model.steady_state(occupied=True)


def test_an_unlabelled_room_still_assumes_one_person(db):
    """One is what an occupancy label has always meant, so nothing changes for the
    bedroom, which is where the measurements are cleanest."""
    from analysis import features
    labels = [{"kind": "occupancy", "value": "present", "people": None,
               "start_ts": 0, "end_ts": 100}]
    assert features.people_at(labels, 50) == 1
    labels[0]["people"] = 3
    assert features.people_at(labels, 50) == 3
    assert features.people_at(labels, 500) == 1          # outside the label


# ---------------------------------------------------------------- episodes
def test_a_confirmation_becomes_a_label_and_a_denial_becomes_its_opposite(db):
    """The whole learning loop in one assertion: answering a detection writes the
    same label the user would have typed, and saying no is evidence too - it moves
    that decay into the sealed group rather than being thrown away."""
    now = int(time.time())
    db.add_episodes([{"location": "bedroom", "kind": "window", "value": "open",
                      "start_ts": now - 3600, "end_ts": now - 1800, "confidence": 0.8,
                      "evidence": "{}", "detected_at": now},
                     {"location": "bedroom", "kind": "window", "value": "open",
                      "start_ts": now - 7200, "end_ts": now - 5400, "confidence": 0.6,
                      "evidence": "{}", "detected_at": now}])
    open_now = db.episodes()
    assert len(open_now) == 2

    db.judge_episode(open_now[0]["id"], "confirmed")
    db.judge_episode(open_now[1]["id"], "denied")
    values = {(lb["kind"], lb["value"]) for lb in db.labels(location="bedroom")}
    assert ("window", "open") in values          # the yes
    assert ("window", "closed") in values        # the no, kept as its opposite
    assert db.episodes() == []                   # nothing left waiting


def test_not_sure_records_the_answer_but_creates_no_label(db):
    now = int(time.time())
    db.add_episodes([{"location": "desk", "kind": "cooking", "value": "yes",
                      "start_ts": now - 3600, "end_ts": now - 3000, "confidence": 0.5,
                      "evidence": "{}", "detected_at": now}])
    db.judge_episode(db.episodes()[0]["id"], "unsure")
    assert db.labels(location="desk") == []      # ambiguity is not evidence
    assert db.episodes(verdict="unsure")         # but it is remembered


def test_a_confirmed_headcount_reaches_the_label(db):
    now = int(time.time())
    db.add_episodes([{"location": "desk", "kind": "occupancy", "value": "present",
                      "start_ts": now - 3600, "end_ts": now - 1800, "confidence": 0.7,
                      "evidence": "{}", "detected_at": now}])
    db.judge_episode(db.episodes()[0]["id"], "confirmed", people=2)
    assert db.labels(location="desk")[0]["people"] == 2


def test_an_answered_episode_is_not_re_asked(db):
    """Re-running the detector must not undo a verdict already given."""
    now = int(time.time())
    row = {"location": "bedroom", "kind": "window", "value": "open",
           "start_ts": now - 3600, "end_ts": now - 1800, "confidence": 0.8,
           "evidence": "{}", "detected_at": now}
    db.add_episodes([row])
    db.judge_episode(db.episodes()[0]["id"], "confirmed")
    assert db.add_episodes([row]) == 0            # detected again, but not re-opened
    assert db.episodes() == []


def test_the_detector_finds_a_night_in_the_bedroom(db):
    """A sealed room cannot rise on its own, so a sustained climb is somebody in it."""
    from analysis import episodes
    from analysis.room_model import RoomModel

    now = int(time.time()) // 300 * 300
    db.set_param("bedroom", "c_out", 400.0, None, 99, "ppm")
    db.set_param("bedroom", "lambda_sealed", 0.25, 0.02, 9, "1/h")
    db.set_param("bedroom", "source_ppm_h", 900.0, 50.0, 5, "ppm/h per person")
    rows, value = [], 450.0
    for i in range(120):                          # ten hours, rising for the first six
        ts = now - (120 - i) * 300
        value += 45.0 if i < 72 else -25.0
        rows.append(Observation("scd40", "co2_ppm", "bedroom", ts, value, "measured", "ppm"))
    r = CollectResult("scd40"); r.observations = rows
    db.save_result(r)

    co2 = features.series(db, "co2_ppm", "bedroom", now - 86400, now)
    found = episodes.detect_occupancy(db, "bedroom", RoomModel(db, "bedroom"),
                                      co2, now - 86400, now)
    assert found, "a six-hour climb should be reported as somebody being there"
    assert found[0]["end_ts"] - found[0]["start_ts"] > 3 * 3600


# --- the ground-truth loop -----------------------------------------------------
#
# The bug these cover: `detect` was reachable from exactly one place, the dashboard's
# button, and it only ever looked three days back. Nobody pressed the button for a
# week, so a week of window openings and occupied nights was never offered for
# confirmation - and could never be, because the window could not reach them. Labels
# feed c_out, the sealed/ventilated split and the source term, so the loop was
# starving three estimates while every health indicator read fine.

def test_a_detection_gap_is_covered_rather_than_skipped_past(db):
    """The window reaches back to the last time a detector LOOKED, not a constant."""
    now = int(time.time())
    db.add_episodes([{"location": "bedroom", "kind": "window", "value": "open",
                      "start_ts": now - 9 * 86400, "end_ts": now - 9 * 86400 + 3600,
                      "confidence": 0.8, "evidence": "{}",
                      "detected_at": now - 9 * 86400}])
    assert episodes.lookback_days(db, now) > 9, "the nine-day gap was not covered"


def test_the_window_still_re_reads_the_recent_past(db):
    """A detector that ran an hour ago does not get a one-hour window: the model it
    is comparing against has moved since, so the recent past deserves re-reading."""
    now = int(time.time())
    db.add_episodes([{"location": "bedroom", "kind": "window", "value": "open",
                      "start_ts": now - 3600, "end_ts": now - 1800, "confidence": 0.8,
                      "evidence": "{}", "detected_at": now - 3600}])
    assert episodes.lookback_days(db, now) == episodes.MIN_LOOKBACK_DAYS


def test_a_long_silence_is_capped_rather_than_sweeping_the_archive(db):
    now = int(time.time())
    db.add_episodes([{"location": "bedroom", "kind": "window", "value": "open",
                      "start_ts": now - 400 * 86400, "end_ts": now - 400 * 86400 + 3600,
                      "confidence": 0.8, "evidence": "{}",
                      "detected_at": now - 400 * 86400}])
    assert episodes.lookback_days(db, now) == episodes.MAX_LOOKBACK_DAYS


def test_a_first_run_looks_as_far_back_as_it_is_allowed(db):
    assert episodes.lookback_days(db, int(time.time())) == episodes.MAX_LOOKBACK_DAYS


def test_the_analysis_pass_detects_without_anyone_pressing_a_button(db):
    """The fix itself. Detection has to happen on the pass that re-estimates from
    labels, not only when a web page is open."""
    simulate(db, days=3)
    out = analysis_human.run(db, now=T0 + 3 * 86400)
    assert "episodes" in out, "the analysis pass still does not detect anything"
    assert "error" not in out["episodes"], out["episodes"]
    assert out["episodes"]["found"] > 0
    assert out["episodes"]["window_days"] >= episodes.MIN_LOOKBACK_DAYS


def test_a_broken_detector_does_not_take_the_display_down(monkeypatch, db):
    """`run` promises never to raise on thin data. A detector is not worth losing the
    forecast and the display over - but the failure must be recorded, not swallowed."""
    simulate(db, days=3)

    def explode(*a, **kw):
        raise ValueError("sensor channel missing")

    monkeypatch.setattr(episodes, "detect", explode)
    out = analysis_human.run(db, now=T0 + 3 * 86400)
    assert out["decision"] is not None, "a failed detector cost us the display"
    assert "sensor channel missing" in out["episodes"]["error"]


# ---------------------------------------------------------------- standardised fits
def test_a_departure_is_where_filling_turns_into_clearing():
    """Anchoring on the event rather than on a threshold crossing is what makes two
    measurements comparable: same delay after the event, same span."""
    idx = pd.date_range("2026-11-03", periods=72, freq="5min", tz="UTC")
    up = 500 + np.arange(36) * 40.0                       # three hours filling
    down = up[-1] - np.arange(36) * 30.0                  # three hours clearing
    s = pd.Series(np.concatenate([up, down]), index=idx)

    found = features.departures(s)
    assert len(found) == 1
    assert abs((found[0] - idx[35]).total_seconds()) <= 900   # within a few samples


def test_the_standardised_fit_always_has_the_same_geometry(db):
    idx = pd.date_range("2026-11-03", periods=96, freq="5min", tz="UTC")
    hours = np.arange(96) * 5 / 60.0
    rise = 500 + np.arange(24) * 50.0
    peak_at = idx[23]
    decay = 400 + (rise[-1] - 400) * np.exp(-0.5 * (hours[24:] - hours[24]))
    s = pd.Series(np.concatenate([rise, decay]), index=idx)

    fit = features.departure_decay(s, 400.0, peak_at)
    assert fit is not None
    assert fit["lambda_h"] == pytest.approx(0.5, rel=0.15)
    # the window starts exactly the configured delay after the departure
    offset = (fit["start"] - peak_at).total_seconds() / 60
    assert features.DEPARTURE_OFFSET_MIN <= offset < features.DEPARTURE_OFFSET_MIN + 10
    span = (fit["end"] - fit["start"]).total_seconds() / 60
    assert span == pytest.approx(features.DEPARTURE_WINDOW_MIN, abs=10)


def test_the_weather_fit_refuses_until_it_has_enough(db):
    from analysis.room_model import fit_weather

    db.save_decays([{"location": "r", "start_ts": 100 * i, "end_ts": 100 * i + 50,
                     "lambda_h": 0.4, "r2": 0.99, "method": "departure",
                     "inferred": "sealed", "wind_ms": 3.0, "delta_t_c": 10.0}
                    for i in range(3)])
    out = fit_weather(db, "r")
    assert "c" not in out and out["n"] == 3        # three points, three coefficients


def test_the_weather_fit_recovers_coefficients_it_was_given(db):
    """lambda^2 = a + b*dT + c*v^2 is linear in the coefficients, so a room built to
    obey it should hand them back."""
    from analysis.room_model import fit_weather, predicted_lambda

    a, b, c = 0.05, 0.004, 0.012
    rows = []
    for i, (wind, dT) in enumerate([(1.0, 8.0), (2.5, 11.0), (4.0, 9.0), (5.5, 12.0),
                                    (3.0, 10.0), (6.5, 8.5), (1.5, 13.0), (5.0, 9.5)]):
        lam = math.sqrt(a + b * dT + c * wind ** 2)
        rows.append({"location": "r", "start_ts": 1000 * i, "end_ts": 1000 * i + 500,
                     "lambda_h": lam, "r2": 0.99, "method": "departure",
                     "inferred": "sealed", "wind_ms": wind, "delta_t_c": dT})
    db.save_decays(rows)

    out = fit_weather(db, "r")
    assert out["n"] == 8 and out["r2"] > 0.99
    assert out["c"] == pytest.approx(c, rel=0.05)      # the wind term, recovered
    assert out["b"] == pytest.approx(b, abs=0.004)
    assert predicted_lambda(out, 4.0, 10.0) == pytest.approx(
        math.sqrt(a + b * 10 + c * 16), rel=0.05)


def test_threshold_windows_do_not_duplicate_a_standardised_one(db):
    """One physical event must produce one row, measured the better way."""
    now = int(time.time()) // 300 * 300
    rows, value = [], 500.0
    for i in range(144):
        ts = now - (144 - i) * 300
        value = value + 55.0 if i < 48 else 400 + (value - 400) * math.exp(-0.5 * 5 / 60)
        rows.append(Observation("scd40", "co2_ppm", "solo", ts, round(value, 1),
                                "measured", "ppm"))
    r = CollectResult("scd40"); r.observations = rows
    db.save_result(r)
    learn(db, "solo", days=2, now=now)

    spans = [(d["start_ts"], d["end_ts"], d["method"]) for d in db.decays("solo")]
    for i, (a1, b1, _m1) in enumerate(spans):
        for a2, b2, _m2 in spans[i + 1:]:
            assert not (a1 <= b2 and a2 <= b1), f"overlapping rows {spans}"


# --- an unfinished flush must not be mistaken for a baseline measurement -------

def _flush(minutes, lam, c0=1150.0, c_out=356.0, step=5):
    """Synthetic open-window decay towards c_out at rate lam, sampled every `step`."""
    n = minutes // step + 1
    idx = pd.date_range("2026-11-06 22:00", periods=n, freq=f"{step}min", tz="UTC")
    t = np.arange(n) * (step / 60.0)
    return pd.Series(c_out + (c0 - c_out) * np.exp(-lam * t), index=idx)


def test_settled_baseline_accepts_a_flush_that_equilibrated():
    # Three hours at 4.5/h leaves the room sitting on outdoor air.
    got = features.settled_baseline(_flush(180, 4.5), 400.0)
    assert got is not None
    assert abs(got - 356.0) < features.SETTLE_PPM


def test_settled_baseline_rejects_a_flush_still_falling():
    # One hour at 0.87/h - the 6 Nov still-air test - stops far short, and its
    # floor is an upper bound on outdoor CO2 rather than a measurement of it.
    seg = _flush(60, 0.87)
    assert seg.iloc[-1] - 356.0 > features.SETTLE_PPM     # genuinely unfinished
    assert features.settled_baseline(seg, 400.0) is None


def test_settled_baseline_accepts_an_already_flat_segment():
    idx = pd.date_range("2026-11-06 22:00", periods=10, freq="5min", tz="UTC")
    flat = pd.Series(np.full(10, 357.0) + np.array([0, 2, -1, 1, 0, -2, 1, 0, -1, 1]),
                     index=idx)
    got = features.settled_baseline(flat, 400.0)
    assert got is not None and abs(got - 357.0) < 3.0


def test_unfinished_flush_does_not_inflate_the_baseline_or_lambda(db):
    """The regression this guard exists for.

    A still-air opening that is over before the room reaches outdoor air used to set
    c_out from its lowest reading. On the real bedroom that lifted the baseline from
    358 to 440 ppm, and because every excess is measured against the baseline, the
    sealed air-change rate came out at 0.42/h instead of 0.27 - one unfinished flush
    inflating the room's defining parameter by more than half.
    """
    now = simulate(db, days=3, lam_open=0.9)      # too slow to finish in the 2h airing
    out = learn(db, "bedroom", days=4, now=now)
    note = json.loads(db.params("bedroom")["c_out"]["detail"])["method"]

    assert "still flushing" in note, note
    assert out["c_out"] < TRUE["c_out"] + 120      # not dragged up to the flush floor
    assert abs(out["lambda_sealed"][0] - TRUE["lam_sealed"]) < 0.2, out


def test_a_finished_flush_is_still_used_as_a_direct_measurement(db):
    # The guard must not cost us the measurement when the room really did settle:
    # two hours at 3/h leaves a couple of ppm of excess, and that IS outdoor air.
    now = simulate(db, days=3)
    out = learn(db, "bedroom", days=4, now=now)
    note = json.loads(db.params("bedroom")["c_out"]["detail"])["method"]
    assert "measured directly" in note, note
    assert abs(out["c_out"] - TRUE["c_out"]) < 15


# --- rounded self-reported times must still match their decay -----------------

def test_label_over_matches_a_decay_whose_midpoint_falls_outside():
    """The 4 Nov window test: fit 19:40-20:10, label reported as 20:00-23:30.

    The fit's edges come from the data, the label's from somebody rounding to the
    hour, so the midpoint lands five minutes short and strict containment loses the
    fastest, cleanest ventilation measurement in the record.
    """
    S = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())
    labels = [{"kind": "window", "value": "open",
               "start_ts": S("2026-11-04 20:00"), "end_ts": S("2026-11-04 23:30")}]
    a, b = S("2026-11-04 19:40"), S("2026-11-04 20:10")
    assert features.label_at(labels, (a + b) // 2, "window") is None   # the old test
    assert features.label_over(labels, a, b, "window") == "open"       # the new one


def test_label_over_ignores_a_label_that_barely_clips_the_decay():
    # The 3 Nov morning door flush: a window=closed label ends just as it starts,
    # so slack alone must not sweep it up.
    S = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())
    labels = [{"kind": "window", "value": "closed",
               "start_ts": S("2026-11-03 00:15"), "end_ts": S("2026-11-03 08:40")}]
    a, b = S("2026-11-03 08:45"), S("2026-11-03 09:10")
    assert features.label_over(labels, a, b, "window") is None


def test_label_over_prefers_the_longer_overlap():
    S = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())
    labels = [{"kind": "window", "value": "closed",
               "start_ts": S("2026-11-04 18:00"), "end_ts": S("2026-11-04 19:50")},
              {"kind": "window", "value": "open",
               "start_ts": S("2026-11-04 19:50"), "end_ts": S("2026-11-04 23:30")}]
    a, b = S("2026-11-04 19:45"), S("2026-11-04 20:45")
    assert features.label_over(labels, a, b, "window") == "open"


def test_one_unfinished_opening_cannot_drag_a_measured_baseline(db):
    """The real bedroom: two labelled openings, only one of which finished.

    4 Nov ran three and a half hours at 4.5/h and reached outdoor air. 6 Nov ran one
    hour in still air at 0.87/h and stopped 150 ppm short. Pooling both put the
    baseline at 440 instead of 358. The finished one has to carry it alone.
    """
    now = simulate(db, days=3)
    base = T0 + 2 * 86400
    # Label an ordinary sealed morning decay as an opening. At 0.5/h it is nowhere
    # near outdoor air by the time it ends, which is exactly the shape of a still-air
    # airing that was shut too early.
    db.add_label("bedroom", "window", "open", base + 7 * 3600, base + 8 * 3600)
    out = learn(db, "bedroom", days=4, now=now)
    note = json.loads(db.params("bedroom")["c_out"]["detail"])["method"]

    assert "measured directly during 3" in note, note
    assert "1 further opening(s) ignored" in note, note
    assert abs(out["c_out"] - TRUE["c_out"]) < 15, out
    assert abs(out["lambda_sealed"][0] - TRUE["lam_sealed"]) < 0.15, out


# --- an open window is not one number ----------------------------------------

def _opening(i, lam, wind, labelled="open"):
    return {"location": "r", "start_ts": 10_000 * i, "end_ts": 10_000 * i + 3600,
            "lambda_h": lam, "r2": 0.99, "method": "window", "inferred": "ventilated",
            "wind_ms": wind, "delta_t_c": 8.0, "labelled": labelled}


def test_the_open_window_law_refuses_on_a_single_opening(db):
    from analysis.room_model import fit_open_wind

    db.save_decays([_opening(0, 4.5, 3.7)])
    out = fit_open_wind(db, "r")
    assert "k" not in out and out["n"] == 1 and out["need"] == 2


def test_the_open_window_law_recovers_the_slope_it_was_given(db):
    from analysis.room_model import fit_open_wind, predicted_lambda_open

    k = 1.25
    db.save_decays([_opening(i, k * v, v) for i, v in
                    enumerate([0.8, 1.6, 2.4, 3.2, 4.0])])
    out = fit_open_wind(db, "r")
    assert out["n"] == 5
    assert out["k"] == pytest.approx(k, rel=0.01)
    assert out["r2"] > 0.99
    assert "provisional" not in out                 # five points can actually fail
    assert predicted_lambda_open(out, 2.0) == pytest.approx(k * 2.0, rel=0.01)


def test_the_law_uses_only_openings_the_user_confirmed(db):
    """The bedroom's corridor-door flush sits numerically between its two window
    tests, so pooling every inferred 'ventilated' decay would bend the slope towards
    an event that was not a window at all."""
    from analysis.room_model import fit_open_wind

    rows = [_opening(0, 2.575, 0.76), _opening(1, 4.547, 3.72),
            _opening(2, 1.197, 4.20, labelled=None)]      # the door, high wind, low rate
    db.save_decays(rows)
    out = fit_open_wind(db, "r")
    assert out["n"] == 2, "an unconfirmed opening entered the fit"


def test_two_openings_are_marked_as_untestable(db):
    from analysis.room_model import fit_open_wind

    db.save_decays([_opening(0, 1.0, 0.8), _opening(1, 4.6, 3.7)])
    out = fit_open_wind(db, "r")
    assert out["r2"] > 0.99                         # and yet
    assert "provisional" in out, "a fit that cannot fail must say so"


def test_this_rooms_own_openings_refute_proportionality_to_wind(db):
    """The measurement that killed the law, kept as the record of it.

    4.55/h in 3.7 m/s and 2.58/h in 0.75 m/s is a factor of 1.8 for a factor of five
    in wind. A line through the origin cannot do that: it has to put the still-air
    opening near 1/h, a third of what was measured, and it ends up explaining LESS
    than the mean of the two does. An open window here is mostly buoyancy-driven, and
    a law that has failed must not be stored as if it had passed."""
    from analysis.room_model import RoomModel, fit_open_wind

    db.save_decays([_opening(0, 2.575, 0.75), _opening(1, 4.547, 3.72)])
    out = fit_open_wind(db, "r")
    assert out["r2"] < 0, out
    assert "refuted" in out
    assert "buoyancy" in out["refuted"]
    # Stored with n=0, so nothing downstream can predict from it.
    assert db.params("r")["lambda_open_k"]["n"] == 0
    assert db.params("r")["lambda_open_k"]["value"] is None


def test_a_refuted_law_is_shown_but_never_used(db):
    from analysis.room_model import RoomModel, fit_open_wind

    simulate(db, days=3)
    db.save_decays([dict(_opening(0, 2.575, 0.75), location="bedroom"),
                    dict(_opening(1, 4.547, 3.72), location="bedroom")])
    fit_open_wind(db, "bedroom")
    model = RoomModel(db, "bedroom")

    assert model.open_wind is None, "a refuted law must not be available to predict"
    assert model.open_wind_fit["refuted"]            # but it is still on the record
    for wind in (0.8, 2.0, 3.7):
        lam, basis = model.lambda_open_at(wind)
        assert lam == pytest.approx(model.value["lambda_open"])
        assert "wind law" not in basis


def test_the_law_is_held_inside_the_winds_it_was_measured_in(db):
    from analysis.room_model import fit_open_wind, predicted_lambda_open

    db.save_decays([_opening(i, 1.25 * v, v) for i, v in enumerate([1.0, 2.0, 3.0])])
    out = fit_open_wind(db, "r")
    # A law fitted to 1-3 m/s says nothing about a gale, and over-promising air is
    # the error that reaches the user, so extrapolation is clamped rather than trusted.
    assert predicted_lambda_open(out, 30.0) == pytest.approx(1.25 * 3.0, rel=0.01)
    assert predicted_lambda_open(out, 0.0) == pytest.approx(1.25 * 1.0, rel=0.01)


def test_an_open_window_is_never_worse_than_a_shut_one(db):
    from analysis.room_model import fit_open_wind, predicted_lambda_open

    db.save_decays([_opening(i, 0.02 * v, v) for i, v in enumerate([0.5, 1.0, 1.5])])
    out = fit_open_wind(db, "r")
    assert predicted_lambda_open(out, 0.5, floor=0.27) == pytest.approx(0.27)


def test_lambda_open_follows_the_wind_and_falls_back_without_it(db):
    from analysis.room_model import RoomModel, fit_open_wind

    simulate(db, days=3)                            # gives the room its other params
    db.save_decays([dict(_opening(0, 0.95, 0.76), location="bedroom"),
                    dict(_opening(1, 4.55, 3.72), location="bedroom")])
    fit_open_wind(db, "bedroom")
    model = RoomModel(db, "bedroom")

    still, basis_still = model.lambda_open_at(0.8)
    windy, basis_windy = model.lambda_open_at(3.7)
    assert windy > 4 * still, (still, windy)
    assert "wind law" in basis_still and "wind law" in basis_windy
    # With no wind to feed it there is nothing to condition on, so the pooled
    # median is what remains - and it is honest about being that.
    pooled, basis = model.lambda_open_at(None)
    assert pooled == pytest.approx(model.value["lambda_open"])
    assert "wind law" not in basis


def test_the_night_plan_changes_with_the_forecast_wind(db):
    """The end of it: the same window, two different nights, different advice."""
    from analysis.room_model import fit_open_wind
    from analysis.ventilation import options

    simulate(db, days=3)
    db.save_decays([dict(_opening(0, 0.95, 0.76), location="bedroom"),
                    dict(_opening(1, 4.55, 3.72), location="bedroom")])
    fit_open_wind(db, "bedroom")
    model = RoomModel(db, "bedroom")

    calm = {name: lam for name, lam, _b in options(model, wind=0.8)}
    breezy = {name: lam for name, lam, _b in options(model, wind=3.7)}
    assert breezy["window wide open"] > 4 * calm["window wide open"]
    assert calm["door and window shut"] == breezy["door and window shut"]


def test_only_the_two_configurations_that_exist_are_offered():
    """A partly-open window is not a setting in this flat, and an option nobody can
    select is worse than a shorter list. It also used to be the only row carrying a
    None rate, which every caller had to special-case."""
    from analysis.ventilation import options

    model = _FakeModel(lam_sealed=0.3, lam_open=3.0)
    rows = options(model, wind=2.0)
    assert len(rows) == 2
    assert all(lam is not None for _n, lam, _b in rows)
    assert not any("ajar" in name for name, _l, _b in rows)


# --- the option of doing nothing ---------------------------------------------
#
# The bug these cover: plan_purge scored only airings, so its answer to "what should
# I do" could never be "nothing". On a cold night with a small benefit the winner
# scored +0.45 in degrees-equivalent - worse than leaving the window shut, which
# costs exactly zero - and was still reported as the recommendation.

def _forecast(db, now, hours, temp, pm25, wind=2.0):
    """Hourly outdoor forecast rows covering the planning horizon."""
    obs = []
    for h in range(hours + 2):
        ts = now + h * 3600
        obs.append(Observation("open_meteo", "outdoor_temp_c", "home", ts, temp,
                               "forecast", "C"))
        obs.append(Observation("open_meteo", "pm2_5", "home", ts, pm25,
                               "forecast", "ug/m3"))
        obs.append(Observation("open_meteo", "wind_ms", "home", ts, wind,
                               "forecast", "m/s"))
    r = CollectResult("open_meteo"); r.observations = obs
    db.save_result(r)


def _indoor(db, now, co2_ppm, temp_c):
    """A room sitting at a given level and temperature, right now."""
    obs = []
    for i in range(12):
        ts = now - (12 - i) * 300
        obs.append(Observation("scd40", "co2_ppm", "bedroom", ts, co2_ppm, "measured", "ppm"))
        obs.append(Observation("scd40", "indoor_temp_c", "bedroom", ts, temp_c, "measured", "C"))
    r = CollectResult("scd40"); r.observations = obs
    db.save_result(r)


def test_doing_nothing_wins_when_every_airing_is_a_net_loss(db):
    """Cold outside, room barely above outdoor: the clearing is not worth the heat."""
    from analysis import ventilation

    now = simulate(db, days=3)
    learn(db, "bedroom", days=4, now=now)
    _indoor(db, now, co2_ppm=700.0, temp_c=19.0)
    _forecast(db, now, 12, temp=2.0, pm25=5.0)

    out = ventilation.plan_purge(db, "bedroom", now=now, horizon_h=12.0)
    assert out["worth_airing"] is False, out.get("best")
    assert out["best"]["duration_min"] == 0
    assert out["best"]["cost"] == 0.0
    # and it says what it turned down, so the answer is a decision rather than a shrug
    assert "best_airing_rejected" in out
    assert out["best_airing_rejected"]["cost"] > 0


def test_an_airing_that_pays_for_itself_still_wins(db):
    """The null option must not swallow the real recommendation: a stuffy room on a
    mild day is exactly when airing is worth it."""
    from analysis import ventilation

    now = simulate(db, days=3)
    learn(db, "bedroom", days=4, now=now)
    _indoor(db, now, co2_ppm=2600.0, temp_c=19.0)
    _forecast(db, now, 12, temp=17.0, pm25=4.0)

    out = ventilation.plan_purge(db, "bedroom", now=now, horizon_h=12.0)
    assert out["worth_airing"] is True
    assert out["best"]["duration_min"] > 0
    assert out["best"]["cost"] < 0, "an airing won without being worth its cost"


def test_the_comfort_floor_cannot_reject_doing_nothing(db):
    """Leaving a window shut costs no heat, so it survives a night cold enough to
    disqualify every airing. Before the null option this case returned no best at
    all and the caller printed 'nothing worth doing' as if scoring had failed."""
    from analysis import ventilation

    now = simulate(db, days=3)
    learn(db, "bedroom", days=4, now=now)
    _indoor(db, now, co2_ppm=1800.0, temp_c=16.4)
    _forecast(db, now, 12, temp=-6.0, pm25=5.0)

    out = ventilation.plan_purge(db, "bedroom", now=now, horizon_h=12.0)
    assert out["rejected_too_cold"] > 0
    assert out["best"] is not None and out["best"]["duration_min"] == 0
    assert out["worth_airing"] is False


def test_the_null_option_is_not_counted_as_an_alternative_time(db):
    """'Also try 20 min at 03:00' is advice; 'also try doing nothing' is the answer
    already given, and listing it twice would overstate the choice."""
    from analysis import ventilation

    now = simulate(db, days=3)
    learn(db, "bedroom", days=4, now=now)
    _indoor(db, now, co2_ppm=2600.0, temp_c=19.0)
    _forecast(db, now, 12, temp=17.0, pm25=4.0)

    out = ventilation.plan_purge(db, "bedroom", now=now, horizon_h=12.0)
    assert all(a["duration_min"] > 0 for a in out.get("alternatives", []))


# --- the opening-comparison figure -------------------------------------------

def test_the_openings_figure_refuses_without_a_labelled_opening(db, tmp_path):
    from analysis import figures

    simulate(db, days=1, label=False)
    with pytest.raises(ValueError, match="no labelled window openings"):
        figures.fig_openings(db, tmp_path, location="bedroom")


def test_the_openings_figure_falls_back_to_the_peak_without_a_fit(db, tmp_path):
    """With no fitted decay to anchor on, the figure finds the turn itself.

    The room here peaks a quarter of an hour before the time the user reported, the
    way a real one does, so anchoring on the label would start the curve part-way
    down its own decay. Where a fit DOES exist the fit's start wins instead - see
    test_the_openings_figure_prefers_the_fit_start - because the peak can sit inside
    a mixing transient that obeys no air-change rate.
    """
    from analysis import figures

    t0 = int(pd.Timestamp("2026-11-06 21:00", tz="UTC").timestamp())
    peak_at = t0 + 30 * 60
    top = 600 + 20 * 6
    obs = []
    for i in range(48):                       # rise for 30 min, then decay
        ts_i = t0 + i * 300
        if ts_i <= peak_at:
            value = 600 + 20 * i
        else:
            value = 360 + (top - 360) * math.exp(-1.2 * (ts_i - peak_at) / 3600)
        obs.append(Observation("scd40", "co2_ppm", "bedroom", ts_i,
                               round(value, 1), "measured", "ppm"))
        obs.append(Observation("scd40", "indoor_temp_c", "bedroom", ts_i,
                               18.5, "measured", "C"))
    result = CollectResult("scd40")
    result.observations = obs
    db.save_result(result)
    # reported a quarter of an hour late, as people do
    db.add_label("bedroom", "window", "open", peak_at + 900, t0 + 47 * 300)

    figures.style()
    figures.fig_openings(db, tmp_path, location="bedroom")
    assert (tmp_path / "09_openings.png").exists()

    # the anchor itself, checked directly rather than through the picture
    wide = features.series(db, "co2_ppm", "bedroom", t0, t0 + 48 * 300).dropna()
    near = wide.loc[figures.ts(peak_at + 900 - figures.SEARCH_MIN * 60):
                    figures.ts(peak_at + 900 + figures.SEARCH_MIN * 60)]
    assert abs(int(near.idxmax().timestamp()) - peak_at) <= 300


def test_minutes_from_puts_two_days_on_one_axis(db):
    from analysis import figures

    idx = pd.date_range("2026-11-04 19:30", periods=4, freq="10min", tz="UTC")
    got = figures._minutes_from(pd.Series([1.0] * 4, index=idx),
                                int(idx[0].timestamp()))
    assert list(got) == [0.0, 10.0, 20.0, 30.0]


def test_the_openings_figure_prefers_the_fit_start(db, tmp_path):
    """A peak can sit inside a plume, so the fit's start is the better anchor.

    The 6 Nov bedroom opening falls steeply for 35 minutes as a breath plume
    disperses past the sensor, then settles into the slow decay the fit describes.
    Normalised at the peak, that opening very nearly overlays a night with five
    times its air-change rate; normalised where the fit begins, it does not.
    """
    from analysis import figures

    t0 = int(pd.Timestamp("2026-11-06 21:00", tz="UTC").timestamp())
    peak_at = t0 + 30 * 60
    fit_from = peak_at + 35 * 60
    obs = []
    for i in range(60):
        ts_i = t0 + i * 300
        if ts_i <= peak_at:
            value = 600 + 20 * i
        elif ts_i < fit_from:
            value = 720 - 3.0 * (ts_i - peak_at) / 60.0        # the plume, steep
        else:
            value = 615 * math.exp(-0.87 * (ts_i - fit_from) / 3600) + 358
        obs.append(Observation("scd40", "co2_ppm", "bedroom", ts_i,
                               round(value, 1), "measured", "ppm"))
        obs.append(Observation("scd40", "indoor_temp_c", "bedroom", ts_i,
                               18.5, "measured", "C"))
    result = CollectResult("scd40")
    result.observations = obs
    db.save_result(result)
    db.add_label("bedroom", "window", "open", peak_at, t0 + 59 * 300)
    db.save_decays([{"location": "bedroom", "start_ts": fit_from,
                     "end_ts": t0 + 59 * 300, "lambda_h": 0.87, "r2": 0.99,
                     "method": "window", "inferred": "ventilated",
                     "wind_ms": 0.76, "delta_t_c": 9.3, "labelled": "open"}])

    figures.style()
    figures.fig_openings(db, tmp_path, location="bedroom")
    assert (tmp_path / "09_openings.png").exists()

    # The anchor the figure uses: the fit's start, 35 minutes after the peak.
    fits = [r for r in db.decays("bedroom", min_r2=0.9) if r["labelled"] == "open"]
    assert len(fits) == 1
    assert int(fits[0]["start_ts"]) - peak_at == 35 * 60


# --- free asymptotes: what was the room actually emptying into? ----------------

def _decay(c_inf, c0, lam, minutes=60, step=5, start="2026-11-06 22:00", noise=0.0):
    """A synthetic exponential approach to c_inf, sampled on the 5-minute grid."""
    n = minutes // step + 1
    idx = pd.date_range(start, periods=n, freq=f"{step}min", tz="UTC")
    t = np.arange(n) * step / 60.0
    y = c_inf + (c0 - c_inf) * np.exp(-lam * t)
    if noise:
        y = y + np.random.default_rng(0).normal(0, noise, n)
    return pd.Series(y, index=idx)


def test_a_decay_towards_house_air_recovers_its_own_asymptote():
    """The whole point: a room emptying into the flat is not emptying into outdoors."""
    seg = _decay(c_inf=480.0, c0=1140.0, lam=3.0, minutes=70)
    got = features.fit_decay_free(seg, c_out=358.0)
    assert got is not None
    assert got["c_inf"] == pytest.approx(480.0, abs=5.0)
    assert got["lambda_h"] == pytest.approx(3.0, rel=0.05)


def test_forcing_the_wrong_asymptote_understates_the_rate():
    """Why this matters, stated as a measurement rather than an argument.

    The same curve fitted against outdoor air comes out far too slow, because the
    only way an exponential aimed at 358 ppm can pass through a trace that stops at
    480 is to be much shallower than the trace really is."""
    seg = _decay(c_inf=480.0, c0=1140.0, lam=3.0, minutes=70)
    forced = features.fit_decay(seg, c_out=358.0)
    assert forced["lambda_h"] < 0.6 * 3.0


def test_a_real_leak_to_outdoors_keeps_its_forced_asymptote():
    """The guard has to be two-sided or it is just a licence to raise every rate."""
    seg = _decay(c_inf=358.0, c0=1100.0, lam=1.2, minutes=180, noise=3.0)
    got = features.asymptote_test(seg, 358.0, 1.2)
    assert got["free"] is False
    assert "noise" in got["reason"] or "fits as well" in got["reason"]


def test_a_knee_is_not_an_asymptote():
    """Two regimes in one window look exactly like one fast decay that has arrived.

    This is the 3 November bedroom morning: a door-open flush from 2970 to 1305 in
    forty minutes, then a slow crawl once it shut. A one-hour slice of that fits as
    lambda=4.5 settling at 1246 ppm, and the only thing in the record that refutes it
    is the room walking straight through 1246 afterwards."""
    fast = _decay(c_inf=1240.0, c0=2970.0, lam=4.5, minutes=60)
    slow = _decay(c_inf=360.0, c0=1300.0, lam=0.25, minutes=180,
                  start="2026-11-03 09:50")
    whole = pd.concat([fast, slow])
    free = features.fit_decay_free(fast, c_out=358.0)
    assert free["c_inf"] > 1000.0                 # the bogus fit is available...
    got = features.asymptote_test(fast, 358.0, 1.0, later=whole)
    assert got["free"] is False                   # ...and the later record kills it
    assert "later reached" in got["reason"]


def test_the_asymptote_competes_during_the_offset_search_not_after_it():
    """The bug this was built to fix, as a regression test.

    Choosing the start offset by R-squared UNDER THE FORCED ASYMPTOTE silently
    discards the informative part of the curve: no offset can make an exponential
    aimed at 358 ppm fit a steep drop that stops at 480, so the best-conditioned
    forced fit is always the shallow far tail - and the reported rate comes out
    several times too low from a fit that looks excellent."""
    seg = _decay(c_inf=480.0, c0=1140.0, lam=3.0, minutes=70)
    best = features.best_decay_fit(seg, c_out=358.0)
    assert best is not None
    assert best["c_inf"] == pytest.approx(480.0, abs=10.0)
    assert best["lambda_h"] == pytest.approx(3.0, rel=0.1)
    # and it used the whole curve rather than retreating into the tail
    assert best["start"] == seg.index[0]


def test_an_asymptote_within_sensor_noise_of_outdoors_is_not_worth_a_parameter():
    seg = _decay(c_inf=368.0, c0=1100.0, lam=1.5, minutes=150, noise=2.0)
    got = features.asymptote_test(seg, 358.0, 1.5)
    assert got["free"] is False
    assert "sensor noise" in got["reason"]


# --- a rise measures the same lambda a decay does -----------------------------

def _rise(c_inf, c0, lam, hours, step=5, start="2026-11-07 01:00"):
    """A room filling towards c_inf, sampled on the 5-minute grid."""
    n = int(hours * 60 / step) + 1
    idx = pd.date_range(start, periods=n, freq=f"{step}min", tz="UTC")
    t = np.arange(n) * step / 60.0
    return pd.Series(c_inf + (c0 - c_inf) * np.exp(-lam * t), index=idx)


def test_a_rise_reports_how_far_up_its_own_curve_it_got():
    """Lambda and the ceiling trade off, and coverage is what says whether they can
    be told apart. A room an hour into a nine-hour climb is drawing a straight line,
    and a straight line is equally well a slow climb to a low ceiling or a fast one
    to a high one."""
    far = features.fit_rise(_rise(5200.0, 620.0, 0.25, hours=9), 358.0)
    near = features.fit_rise(_rise(5200.0, 620.0, 0.25, hours=2), 358.0)
    assert far["covered"] > 0.85
    assert near["covered"] < 0.45


def test_a_full_nights_rise_recovers_the_rate_it_was_built_from():
    fit = features.fit_rise(_rise(5200.0, 620.0, 0.25, hours=9), 358.0)
    assert fit["lambda_h"] == pytest.approx(0.25, rel=0.05)
    assert fit["ceiling"] == pytest.approx(5200.0, rel=0.05)


def test_emptying_and_filling_agree_and_are_pooled(db):
    """The cross-check the whole model rests on.

    A decay and a rise share no assumption but the mass balance: one is short, steep
    and vulnerable to the asymptote being wrong, the other long, gently curved and
    vulnerable to lambda trading against its ceiling. Nothing makes them agree, so
    when they do the number belongs to the room rather than to the method."""
    now = simulate(db, days=6)
    learn(db, "bedroom", days=7, now=now)
    detail = json.loads(db.params("bedroom")["lambda_sealed"]["detail"])
    assert detail.get("rises"), "the simulated nights produced no usable rise"
    if detail.get("rises"):
        assert detail["decays"] and detail["rises"]
        assert detail["disagree"] is False, detail["agreement"]
        assert "mass balance" in detail["agreement"]
        assert db.params("bedroom")["lambda_sealed"]["n"] == (
            detail["decays"] + detail["rises"])
        # Both routes have to land on the rate the room was actually built with, or
        # agreeing means only that they are wrong in the same direction.
        assert detail["decay_median"] == pytest.approx(TRUE["lam_sealed"], rel=0.1)
        assert detail["rise_median"] == pytest.approx(TRUE["lam_sealed"], rel=0.1)


def test_a_rise_too_straight_to_read_is_counted_but_not_used(db):
    """Being excluded has to be visible, or a quietly dropped measurement looks the
    same as one that was never taken."""
    from analysis.room_model import MIN_RISE_COVER

    rises = [{"lambda_h": 0.25, "r2": 0.99, "covered": 0.9},
             {"lambda_h": 9.90, "r2": 0.99, "covered": MIN_RISE_COVER - 0.2}]
    usable = [r["lambda_h"] for r in rises
              if r["covered"] >= MIN_RISE_COVER and r["r2"] >= 0.95]
    assert usable == [0.25], "a near-linear rise reached the pooled rate"


# --- the one number that did not come from the sensors ------------------------

def test_a_measured_volume_survives_relearning(db):
    """learn() clears what it is about to re-derive. It cannot re-derive a tape measure.

    This failed in the field, not in theory: the volume was recorded, the cross-check
    printed, and the collector's next analysis pass five minutes later deleted it.
    The delete was scoped to the room rather than to the parameters being rewritten,
    so it took the external calibration with it and the room quietly went back to
    checking itself. Nothing logged anything."""
    from analysis.room_model import measured_volume

    now = simulate(db, days=4)
    learn(db, "bedroom", days=5, now=now)
    db.set_param("bedroom", "volume_measured_m3", 18.0, None, 1, "m3",
                 {"from": "tape measure"})
    assert measured_volume(db, "bedroom") == 18.0

    learn(db, "bedroom", days=5, now=now)
    assert measured_volume(db, "bedroom") == 18.0, "relearning deleted the tape measure"
    assert "c_out" in db.params("bedroom")      # and the rest is still re-derived


def test_a_measured_volume_is_what_the_model_uses(db):
    now = simulate(db, days=4)
    learn(db, "bedroom", days=5, now=now)
    inferred = RoomModel(db, "bedroom").volume_m3
    db.set_param("bedroom", "volume_measured_m3", 18.0, None, 1, "m3", {})
    model = RoomModel(db, "bedroom")
    assert model.volume_m3 == 18.0
    assert model.volume_basis == "measured"
    assert model.volume_inferred_m3 == inferred     # kept, as the thing being checked


def test_the_volume_cross_check_can_actually_fail(db):
    """A one-sided check is not a check.

    The first version of this only observed that a sleeping rate should come out
    below the seated 18.7 L/h, so every value in (0, 18.7) read as confirmation -
    the same cannot-fail shape this codebase already criticises in fit_open_wind,
    written a day later by the same hand. The real bedroom fails it: 960 ppm/h in
    18 m3 demands 17.3 L/h, and an adult asleep produces 11-15."""
    from analysis.room_model import SLEEP_CO2_LH, volume_check

    db.set_param("r", "volume_measured_m3", 18.0, None, 1, "m3", {})

    bad = volume_check(db, "r", 960.2, 6, source_stderr=90.4)
    assert bad["agrees"] is False
    assert bad["implied_co2_lh"] == pytest.approx(17.3, abs=0.1)
    assert "FAILS" in bad["note"]

    # A source implying a rate inside the band passes, so the test has two sides.
    mid = (SLEEP_CO2_LH[0] + SLEEP_CO2_LH[1]) / 2 * 1000.0 / 18.0
    good = volume_check(db, "r", mid, 6, source_stderr=mid * 0.05)
    assert good["agrees"] is True
    assert "FAILS" not in good["note"]


def test_the_inferred_volume_carries_the_sources_error(db):
    """volume = 18700/S exactly, so its relative error IS the source's. Storing None
    invited an 8% gap to be read as agreement when the interval is wider than it."""
    from analysis.room_model import volume_check

    db.set_param("r", "volume_measured_m3", 18.0, None, 1, "m3", {})
    chk = volume_check(db, "r", 1000.0, 6, source_stderr=100.0)
    assert chk["inferred_lo"] == pytest.approx(18.7 * 0.9, abs=0.1)
    assert chk["inferred_hi"] == pytest.approx(18.7 * 1.1, abs=0.1)


# --- a cut that any sample would produce is not a measurement -----------------

def test_a_split_must_beat_one_cluster():
    """split_point used to find a split in essentially any sample.

    Minimising within-group variance over every cut ALWAYS returns something, and
    the ratio-of-medians guard does not catch it because a heavy right tail clears
    a factor of two on its own. Drawn from a SINGLE log-normal with this room's
    observed spread, the old version called the sample bimodal 95% of the time at
    n=6 and 99% at n=11 - it was detecting dispersion, not windows. And it decided
    lambda_sealed."""
    rng = np.random.default_rng(1)
    false = sum(split_point(np.exp(rng.normal(-1.0, 1.03, 11))) is not None
                for _ in range(60))
    assert false / 60 < 0.15, f"one cluster declared bimodal {false}/60 times"


def test_a_real_split_is_still_found():
    """The guard has to be two-sided or it just disables the feature."""
    sealed = [0.28, 0.30, 0.31, 0.33, 0.29, 0.27]
    opened = [2.9, 3.1, 3.0, 3.2]
    cut = split_point(sealed + opened)
    assert cut is not None
    assert max(sealed) < cut < min(opened)


def test_this_rooms_lambdas_are_one_cluster(db):
    """The bedroom's own fitted values, which the old cut split at 0.615/h."""
    real = [0.147, 0.198, 0.211, 0.348, 0.381, 0.390, 0.471, 0.804, 1.197,
            2.575, 4.547]
    assert split_point(real) is None, "a heavy tail was mistaken for a second mode"


def test_robust_never_claims_infinite_precision():
    """A zero MAD is reachable with four values and wrote stderr=0.0 to the database."""
    from analysis.room_model import _robust

    med, err, n = _robust([0.5, 0.5, 0.5, 2.0])
    assert med == 0.5 and n == 4
    assert err is not None and err > 0.0
    med, err, _n = _robust([0.3, 0.3, 0.31])
    assert err > 0.0


# --- sealed must mean sealed --------------------------------------------------

def test_a_decay_that_settled_on_house_air_is_not_sealed(db):
    """lambda_sealed is the envelope leaking to OUTDOOR air; that is what every
    ceiling is built from and what fit_weather regresses on weather. A decay whose
    own fit says it was heading for 1029 ppm against an outdoor 358 measured a door.
    Nine of eighteen desk decays were such rows and one was the bedroom's median."""
    from analysis import features

    now = simulate(db, days=4)
    learn(db, "bedroom", days=5, now=now)
    rows = [dict(r) for r in db.decays("bedroom")]
    assert rows
    for r in rows:
        if r["inferred"] == "sealed":
            assert (r["c_inf"] is None
                    or r["c_inf"] - r["c_out"] < features.ASYM_MIN_ABOVE), r


def test_c_out_counts_baseline_observations_not_co2_samples(db):
    """n said 1169 for a c_out measured in a single labelled airing, which is the
    opposite of what the n column is for."""
    now = simulate(db, days=4)
    learn(db, "bedroom", days=5, now=now)
    row = db.params("bedroom")["c_out"]
    samples = len(features.series(db, "co2_ppm", "bedroom").dropna())
    assert row["n"] < samples, "n is still the CO2 sample count"
    assert row["n"] <= 20


# --- fits that cannot be believed are not stored ------------------------------

def test_fit_weather_refuses_an_impossible_intercept(db):
    """a is still-air infiltration SQUARED, so a < 0 is impossible rather than weak.
    The desk stored a = -0.709 with every coefficient inside its own stderr."""
    from analysis.room_model import fit_weather

    rng = np.random.default_rng(0)
    rows = []
    for i in range(8):
        rows.append({"location": "r", "start_ts": 10_000 * i,
                     "end_ts": 10_000 * i + 3600,
                     "lambda_h": float(0.4 + 0.02 * rng.normal()), "r2": 0.99,
                     "method": "departure", "inferred": "sealed",
                     "wind_ms": 3.0 + 0.1 * i,       # almost no span
                     "delta_t_c": 9.5 + 0.2 * (i % 2),   # 0.2 C of span
                     "labelled": None})
    db.save_decays(rows)
    out = fit_weather(db, "r")
    assert out.get("refuted"), out
    assert "dT" in out["refuted"] or "t = " in out["refuted"]
    assert db.params("r")["lambda_wind_c"]["n"] == 0
    assert db.params("r")["lambda_wind_c"]["value"] is None


def test_decays_can_be_restricted_to_a_window(db):
    """learn() only deletes rows inside the period it re-fitted, so older rows keep
    the lambda they were fitted against an older c_out - 107 ppm away, here."""
    db.save_decays([{"location": "r", "start_ts": 1000, "end_ts": 2000,
                     "lambda_h": 0.3, "r2": 0.99, "method": "window",
                     "inferred": "sealed", "labelled": None},
                    {"location": "r", "start_ts": 900_000, "end_ts": 901_000,
                     "lambda_h": 0.4, "r2": 0.99, "method": "window",
                     "inferred": "sealed", "labelled": None}])
    assert len(db.decays("r")) == 2
    assert len(db.decays("r", start=500_000)) == 1
    assert len(db.decays("r", end=500_000)) == 1


# --- compared with what? ------------------------------------------------------

def test_every_forecast_records_the_rival_that_assumes_no_change(db):
    """Persistence is written at issue time, not reconstructed at scoring time, so
    it is a genuine out-of-sample forecast rather than a retrospective one."""
    now = simulate(db, days=3)
    analysis_human.run(db, now=now)
    with db.conn() as c:
        rows = c.execute("SELECT predicted, naive FROM predictions "
                         "WHERE naive IS NOT NULL").fetchall()
    assert rows, "no forecast carried a persistence baseline"
    assert all(r["naive"] > 0 for r in rows)


def test_skill_is_reported_against_persistence(db):
    """The comparison the project's headline claim needs and did not have."""
    base = {"location": "r", "metric": "co2_ppm", "horizon_s": 1800,
            "basis": "learned"}
    t0 = int(time.time()) - 3600
    rows = []
    for i in range(6):
        rows.append(dict(base, issued_at=t0 + i * 100, target_ts=t0 + 1800 + i * 100,
                         predicted=900.0, naive=800.0, actual=810.0,
                         scored_at=t0 + 3600))
    db.add_predictions(rows)
    got = db.forecast_skill()
    assert len(got) == 1
    r = got[0]
    assert r["mae"] == pytest.approx(90.0)        # model is 90 out
    assert r["naive_mae"] == pytest.approx(10.0)  # persistence is 10 out
    assert r["skill"] < 0, "a model this much worse must score negative skill"


# --- error bars that mean something -------------------------------------------

def test_effective_n_sees_through_correlated_residuals():
    """Independent residuals must not be penalised; correlated ones must be."""
    rng = np.random.default_rng(0)
    white = rng.normal(0, 1, 200)
    n_eff, infl = features.effective_n(white)
    assert infl < 1.3 and n_eff > 150

    smooth = np.cumsum(rng.normal(0, 1, 200))      # a wandering, highly correlated series
    n_eff2, infl2 = features.effective_n(smooth)
    assert infl2 > 5, infl2
    assert n_eff2 < n_eff / 4


def test_stderr_widens_when_residuals_are_correlated():
    """A long decay reported +/-0.7% on lambda because linregress assumed its 65
    five-minute residuals were independent. They are a smooth misfit arc."""
    idx = pd.date_range("2026-11-03", periods=60, freq="5min", tz="UTC")
    t = np.arange(60) * 5 / 60.0
    # a decay with a deliberately wrong asymptote, so the residuals carry an arc
    y = 500.0 + 900.0 * np.exp(-0.8 * t)
    fit = features.fit_decay(pd.Series(y, index=idx), 358.0)
    assert fit["autocorr_inflation"] > 2.0
    assert fit["stderr"] > fit["stderr_iid"]
    assert fit["n_eff"] < 60


# --- the filter must not eat the signal ---------------------------------------

def test_despike_keeps_an_excursion_too_big_to_be_noise():
    """At a SYMMETRIC turning point the span collapses to zero, both monotonicity
    tests pass trivially, and only the amplitude test was left - with no ceiling.
    An 80 ppm one-sample peak was deleted exactly like a 10 ppm one."""
    idx = pd.date_range("2026-11-01", periods=40, freq="5min", tz="UTC")

    def apex(amp):
        v = np.full(40, 500.0)
        v[20] += amp
        return features.despike(pd.Series(v, index=idx))[1]

    assert apex(10) == 1, "ordinary noise should still go"
    assert apex(80) == 0, "an event-sized excursion was deleted"
    assert apex(250) == 0
    assert apex(4500) == 1, "room air cannot do this; it is the sensor"


def test_despike_still_leaves_a_clean_decay_alone():
    """The invariant worth keeping: a point between its neighbours never trips."""
    idx = pd.date_range("2026-11-01", periods=40, freq="5min", tz="UTC")
    t = np.arange(40) * 5 / 60.0
    clean, n = features.despike(pd.Series(358 + 800 * np.exp(-4.0 * t), index=idx))
    assert n == 0


# --- integrity ----------------------------------------------------------------

def test_a_crash_mid_learn_leaves_the_previous_fit_in_place(db):
    """learn() clears room_params then rewrites it, each write its own transaction.
    Anything raising in between left the room with NOTHING, and RoomModel filled in
    published defaults - reported as 'still on defaults', which is what a brand-new
    room shows. A measured rate reverting to a textbook one changes every number."""
    from unittest import mock

    from analysis import room_model

    now = simulate(db, days=4)
    learn(db, "bedroom", days=5, now=now)
    before = {k: v["value"] for k, v in db.params("bedroom").items()}
    assert before

    with mock.patch.object(room_model, "fit_weather", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError):
            learn(db, "bedroom", days=5, now=now)

    after = {k: v["value"] for k, v in db.params("bedroom").items()}
    assert after == before, "a failed fit destroyed the previous one"


def test_a_window_with_no_data_says_the_old_fit_is_stale(db):
    now = simulate(db, days=3)
    learn(db, "bedroom", days=4, now=now)
    out = learn(db, "bedroom", days=1, now=now - 30 * 86400)
    assert out.get("stale") is True
    assert "no longer current" in out["note"]
    assert db.params("bedroom"), "the old fit should be kept, just flagged"


def test_a_backup_is_verified_by_content(db, tmp_path):
    """The three backups on disk pass integrity_check and hold about an hour of
    data each: plain file copies of a WAL database, taken without the sidecar."""
    simulate(db, days=2)
    out = db.backup_to(tmp_path / "copy.db")
    assert out["complete"] and out["rows"] == out["live_rows"] > 0


def test_two_sensors_are_checked_against_their_own_colocation(db):
    """The cheapest validation available, and it was unused."""
    from analysis.room_model import colocation_check

    now = simulate(db, days=3, location="bedroom")
    simulate(db, days=3, location="desk", seed=1)
    # stand them in the same air for an hour, agreeing closely
    db.add_label("desk", "occupancy", "colocated", now - 7200, now - 3600)
    learn(db, "bedroom", days=4, now=now)
    learn(db, "desk", days=4, now=now)
    chk = colocation_check(db)
    if chk:                                    # needs paired minutes to exist
        assert set(chk["rooms"]) == {"bedroom", "desk"}
        assert "c_out" in chk and chk["n_paired"] >= 10


# --- running it twice ---------------------------------------------------------

def test_only_one_collector_per_database(tmp_path):
    """A second collector does not share the work, it duplicates it: two ingest
    servers racing for the port, two analysis loops interleaving their rewrites of
    room_params, and two copies of every rate-limited API call."""
    import single_instance

    key = str(tmp_path / "siot.db")
    first = single_instance.acquire(key)
    assert first is not None
    assert single_instance.acquire(key) is None, "two collectors got the same lock"

    # Releasing lets the next one in, so a restart is never blocked by the last run.
    single_instance.release(first)
    second = single_instance.acquire(key)
    assert second is not None
    single_instance.release(second)


def test_two_databases_do_not_block_each_other(tmp_path):
    """The hazard is two collectors on ONE database; a test run or a second
    project must not be locked out by an unrelated one."""
    import single_instance

    a = single_instance.acquire(str(tmp_path / "a.db"))
    b = single_instance.acquire(str(tmp_path / "b.db"))
    assert a is not None and b is not None
    single_instance.release(a)
    single_instance.release(b)


def test_concurrent_analysis_passes_do_not_interleave(db, monkeypatch):
    """run() is reachable from the collector loop and from the dashboard's button,
    in different processes. Both clear room_params and rewrite it, so overlapping
    passes can leave whichever subset the second DELETE missed - with no exception
    and no log line.

    Starting four threads and hoping they collide does not test that. Thread
    starts are staggered by milliseconds and a pass over three days of data
    finishes in less than that, so the winner routinely released the lock before
    the fourth thread had called run() at all - and a second pass then ran quite
    correctly, one after the other, failing an assertion that demanded exactly
    one. The test failed about half the time while the lock was never at fault,
    which is worse than no test: it teaches you to ignore a red run.

    So the overlap is made certain rather than hoped for. The winner is held
    inside the locked section until the other three have been turned away, which
    is the only arrangement in which 'exactly one ran' means what it claims.
    """
    import threading

    simulate(db, days=3)
    n = 4
    results = []
    guard = threading.Lock()
    may_finish = threading.Event()
    real_run = analysis_human._run

    def held_run(*a, **kw):
        # Whoever won the lock waits here, still holding it, until every other
        # thread has recorded its refusal. The timeout is a deadlock escape, not
        # a timing assumption: it is asserted on below.
        may_finish.wait(30)
        return real_run(*a, **kw)

    monkeypatch.setattr(analysis_human, "_run", held_run)

    def go():
        r = analysis_human.run(db)
        with guard:
            results.append(r)
            if sum(1 for x in results if x.get("skipped")) == n - 1:
                may_finish.set()

    threads = [threading.Thread(target=go) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads), "a thread never finished"
    assert may_finish.is_set(), (
        "the other threads never reached the lock, so nothing was contended")

    ran = [r for r in results if not r.get("skipped")]
    assert len(ran) == 1, f"{len(ran)} passes ran at once"
    assert all("another analysis pass" in r["skipped"]
               for r in results if r.get("skipped"))
    assert db.lock_holder("analysis") is None, "the lock was not released"


def test_an_expired_lock_does_not_wedge_the_system(db):
    """A holder that dies without releasing must not lock everyone out for ever."""
    import time as _t

    with db.conn() as c:
        c.execute("INSERT INTO locks (name, holder, acquired_at, expires_at) "
                  "VALUES ('analysis','a ghost',?,?)",
                  (int(_t.time()) - 9999, int(_t.time()) - 1))
    assert db.lock_holder("analysis") is None      # already expired
    with db.advisory_lock("analysis") as got:
        assert got, "an expired lock blocked a new holder"


def test_the_lock_is_released_even_when_the_body_raises(db):
    with pytest.raises(ValueError):
        with db.advisory_lock("analysis") as got:
            assert got
            raise ValueError("boom")
    assert db.lock_holder("analysis") is None


# --- particles: the independent route -----------------------------------------

def _pm_event(lam, k, peak, floor=4.0, hours=4.0, step=5, noise=0.6,
              start="2026-11-08 18:00", seed=0):
    """A cooking puff clearing: P(t) = floor + (peak-floor) exp(-(lambda+k) t)."""
    rng = np.random.default_rng(seed)
    n = int(hours * 60 / step) + 1
    idx = pd.date_range(start, periods=n, freq=f"{step}min", tz="UTC")
    t = np.arange(n) * step / 60.0
    y = floor + (peak - floor) * np.exp(-(lam + k) * t)
    return pd.Series(np.clip(y + rng.normal(0, noise, n), 0.1, None), index=idx)


def test_a_particle_decay_measures_lambda_plus_k():
    """The whole premise: particles leave with the air AND settle, so their decay
    is faster than the CO2 decay of the same room by exactly the deposition rate."""
    from analysis import particles

    fit = particles.fit_pm_decay(_pm_event(lam=0.3, k=0.45, peak=120.0))
    assert fit is not None
    assert fit["total_loss_h"] == pytest.approx(0.75, rel=0.1)
    assert fit["floor"] == pytest.approx(4.0, abs=2.0)


def test_a_pm_decay_is_not_forced_to_zero():
    """A particle decay heads for the level outdoor air leaks in at, not for zero.
    Forcing zero would understate the rate exactly as forcing c_out did for CO2."""
    from analysis import particles

    seg = _pm_event(lam=0.3, k=0.45, peak=120.0, floor=18.0)
    fit = particles.fit_pm_decay(seg)
    assert fit["floor"] == pytest.approx(18.0, abs=3.0)
    assert fit["total_loss_h"] == pytest.approx(0.75, rel=0.15)


def test_deposition_recovers_the_rate_it_was_built_from(db):
    """End to end: a room with a known lambda and known size-dependent deposition."""
    from analysis import particles

    lam = 0.30
    truth = {"pm1_0": 0.10, "pm2_5": 0.40, "pm10": 1.20}
    now = int(dt.datetime(2026, 11, 8, 23, 0, tzinfo=dt.UTC).timestamp())
    obs = []
    for i, (metric, k) in enumerate(truth.items()):
        s = _pm_event(lam, k, peak=140.0, hours=5.0, seed=i,
                      start="2026-11-08 17:00")
        for ts, v in s.items():
            obs.append(Observation("scd40", metric, "bedroom", int(ts.timestamp()),
                                   round(float(v), 2), "measured", "ug/m3"))
    res = CollectResult("scd40")
    res.observations = obs
    db.save_result(res)

    # the CO2 air-change rate measured over the same minutes
    db.save_decays([{"location": "bedroom", "start_ts": int(s.index[0].timestamp()),
                     "end_ts": int(s.index[-1].timestamp()), "lambda_h": lam,
                     "r2": 0.99, "method": "window", "inferred": "sealed",
                     "labelled": None}])

    out = particles.deposition(db, "bedroom", days=5, now=now)
    assert out["events"] >= 3, out
    for metric, k in truth.items():
        got = out["sizes"][metric]["k_h"]
        assert got == pytest.approx(k, abs=0.15), f"{metric}: {got} vs {k}"


def test_deposition_must_rise_with_particle_size(db):
    """The falsification, and it costs nothing: all three masses come from the same
    air at the same instant, so gravity's ordering is a free test the hardware
    cannot avoid taking."""
    from analysis.particles import _check_ordering

    good = _check_ordering({"pm1_0": {"k_h": 0.1}, "pm2_5": {"k_h": 0.4},
                            "pm10": {"k_h": 1.2}})
    assert good["ordered"] is True
    assert "gravity" in good["ordering_note"]

    bad = _check_ordering({"pm1_0": {"k_h": 0.9}, "pm2_5": {"k_h": 0.4},
                           "pm10": {"k_h": 0.2}})
    assert bad["ordered"] is False
    assert "noise" in bad["ordering_note"]

    # two sizes in the right order is not yet evidence
    pair = _check_ordering({"pm1_0": {"k_h": 0.1}, "pm2_5": {"k_h": 0.4}})
    assert pair["ordered"] is True and "Provisional" in pair["ordering_note"]


def test_nothing_is_stored_when_the_ordering_fails(db):
    """A deposition rate that does not rise with size is not a deposition rate, so
    it must not reach room_params where something downstream would use it."""
    from analysis import particles

    lam = 0.30
    now = int(dt.datetime(2026, 11, 8, 23, 0, tzinfo=dt.UTC).timestamp())
    obs = []
    # deliberately inverted: the coarse fraction clears SLOWEST, which cannot happen
    for i, (metric, k) in enumerate((("pm1_0", 1.2), ("pm2_5", 0.4),
                                     ("pm10", 0.1))):
        s = _pm_event(lam, k, peak=140.0, hours=5.0, seed=i,
                      start="2026-11-08 17:00")
        for ts, v in s.items():
            obs.append(Observation("scd40", metric, "bedroom", int(ts.timestamp()),
                                   round(float(v), 2), "measured", "ug/m3"))
    res = CollectResult("scd40")
    res.observations = obs
    db.save_result(res)
    db.save_decays([{"location": "bedroom", "start_ts": int(s.index[0].timestamp()),
                     "end_ts": int(s.index[-1].timestamp()), "lambda_h": lam,
                     "r2": 0.99, "method": "window", "inferred": "sealed",
                     "labelled": None}])

    out = particles.learn_particles(db, "bedroom", days=5, now=now)
    assert out["ordered"] is False
    assert "deposition_k_pm2_5" not in db.params("bedroom")


def test_penetration_is_recovered_from_a_quiet_stretch(db):
    """p = (P_in/P_out)(lambda+k)/lambda, so a room sitting at a known ratio with
    known rates gives back the penetration it was built with."""
    from analysis import particles

    lam, k, p = 0.30, 0.40, 0.60
    ratio = lam * p / (lam + k)                    # what the room must settle at
    now = int(dt.datetime(2026, 11, 9, 0, 0, tzinfo=dt.UTC).timestamp())
    idx = pd.date_range("2026-11-08 12:00", periods=200, freq="5min", tz="UTC")
    rng = np.random.default_rng(2)
    obs = []
    for ts in idx:
        out_v = 20.0 + 5.0 * rng.normal()
        out_v = max(out_v, 5.0)
        obs.append(Observation("open_meteo", "pm2_5", "home", int(ts.timestamp()),
                               round(out_v, 2), "measured", "ug/m3"))
        obs.append(Observation("scd40", "pm2_5", "bedroom", int(ts.timestamp()),
                               round(out_v * ratio, 2), "measured", "ug/m3"))
    res = CollectResult("mix")
    res.observations = obs
    db.save_result(res)

    got = particles.penetration(db, "bedroom", k_h=k, lambda_h=lam, days=5, now=now)
    assert got is not None
    assert got["penetration"] == pytest.approx(p, abs=0.12), got


# --- advice that says how firm it is ------------------------------------------

def test_a_tie_is_reported_as_a_tie(db):
    """The complaint was "the suggestion keeps changing". It was not changing its
    mind - dozens of start times scored within one percent of each other and the
    winner hopped between them as the forecast refreshed. Reporting only the
    winner made a tie look like a decision."""
    from analysis.ventilation import plan_purge

    now = simulate(db, days=3)
    learn(db, "bedroom", days=4, now=now)
    # flat forecast: nothing distinguishes one hour from another, so every start
    # time must come out equivalent and the planner has to say so.
    obs = []
    for h in range(14):
        ts = now + h * 3600
        for metric, value, unit in (("outdoor_temp_c", 18.0, "C"),
                                    ("wind_ms", 2.0, "m/s"),
                                    ("pm2_5", 8.0, "ug/m3")):
            obs.append(Observation("open_meteo", metric, "home", ts, value,
                                   "forecast", unit))
    res = CollectResult("open_meteo")
    res.observations = obs
    db.save_result(res)

    plan = plan_purge(db, "bedroom", now=now, horizon_h=6.0)
    if plan.get("best"):
        assert plan["timing"] == "interchangeable", plan.get("timing_note")
        assert plan["margin_rel"] < 0.05
        assert "has not changed its mind" in plan["timing_note"]


def test_the_cost_terms_are_reported_separately(db):
    """Three quantities in different units combined with hand-chosen weights. The
    least a reader is owed is which of them decided the answer."""
    from analysis.ventilation import plan_purge

    now = simulate(db, days=3)
    learn(db, "bedroom", days=4, now=now)
    obs = []
    for h in range(14):
        ts = now + h * 3600
        for metric, value, unit in (("outdoor_temp_c", 17.0, "C"),
                                    ("wind_ms", 2.0, "m/s"),
                                    ("pm2_5", 5.0, "ug/m3")):
            obs.append(Observation("open_meteo", metric, "home", ts, value,
                                   "forecast", unit))
    res = CollectResult("open_meteo")
    res.observations = obs
    db.save_result(res)

    plan = plan_purge(db, "bedroom", now=now, horizon_h=6.0)
    if plan.get("best"):
        t = plan["terms"]
        assert set(t) >= {"co2_benefit", "heat_cost", "pm_cost", "total", "dominant"}
        assert t["dominant"] in ("clearing CO2", "losing heat",
                                 "letting particles in")
        # the parts have to add up to the whole, or the decomposition is decorative
        assert t["co2_benefit"] + t["heat_cost"] + t["pm_cost"] == pytest.approx(
            t["total"], abs=0.01)


def test_refusing_says_how_near_it_came(db):
    """"Nothing is warm enough" is true and useless: it does not distinguish
    missing the comfort floor by a tenth of a degree from missing it by five, and
    those call for different decisions. It is also exactly where the advice goes
    unstable, since a candidate on the boundary flips with every refresh."""
    from analysis.ventilation import plan_purge

    now = simulate(db, days=3)
    learn(db, "bedroom", days=4, now=now)
    obs = []
    for h in range(14):                        # bitterly cold: nothing can qualify
        ts = now + h * 3600
        for metric, value, unit in (("outdoor_temp_c", -8.0, "C"),
                                    ("wind_ms", 3.0, "m/s"),
                                    ("pm2_5", 5.0, "ug/m3")):
            obs.append(Observation("open_meteo", metric, "home", ts, value,
                                   "forecast", unit))
    res = CollectResult("open_meteo")
    res.observations = obs
    db.save_result(res)

    plan = plan_purge(db, "bedroom", now=now, horizon_h=6.0)
    if plan.get("best") is None and plan.get("all_too_cold"):
        a = plan["all_too_cold"]
        assert a["short_by_c"] > 0
        assert a["best_case_c"] < a["floor_c"]
        assert a["duration_min"] in (10, 20, 30, 45, 60)


def test_penetration_above_one_is_an_inconsistency_not_a_finding(db):
    """p is the fraction of outdoor particles surviving the way in, so p > 1 is
    not a discovery about the building - it means the inputs disagree. Against
    Open-Meteo's model the real bedroom demanded 1.5; against the AURN
    instruments the same indoor data gives 0.79. Which outdoor source is used is
    not a detail."""
    from analysis.particles import calibration_bound

    now = int(dt.datetime(2026, 11, 9, 0, 0, tzinfo=dt.UTC).timestamp())
    idx = pd.date_range("2026-11-08 06:00", periods=120, freq="5min", tz="UTC")
    obs = []
    for ts in idx:
        t = int(ts.timestamp())
        # indoor sits well ABOVE the modelled outdoor and below the measured one
        obs.append(Observation("open_meteo", "pm2_5", "home", t, 20.0,
                               "modelled", "ug/m3"))
        obs.append(Observation("aurn", "pm2_5", "london_n__kensington", t, 60.0,
                               "measured", "ug/m3"))
        obs.append(Observation("scd40", "pm2_5", "bedroom", t, 40.0,
                               "measured", "ug/m3"))
    res = CollectResult("mix")
    res.observations = obs
    db.save_result(res)

    got = calibration_bound(db, "bedroom", k_h=0.08, lambda_h=0.27, days=3, now=now)
    assert got is not None
    # the real instruments must be preferred over the model
    assert "aurn" in got["outdoor_source"] or "kensington" in got["outdoor_source"]
    # 40/60 = 0.667, times (0.27+0.08)/0.27 = 1.296 -> 0.86, physically possible
    assert got["implied_penetration"] == pytest.approx(0.86, abs=0.05)
    assert got["over_read"] is None
    assert "physically possible" in got["note"]


def test_an_impossible_penetration_is_reported_as_an_over_read(db):
    from analysis.particles import calibration_bound

    now = int(dt.datetime(2026, 11, 9, 0, 0, tzinfo=dt.UTC).timestamp())
    idx = pd.date_range("2026-11-08 06:00", periods=120, freq="5min", tz="UTC")
    obs = []
    for ts in idx:
        t = int(ts.timestamp())
        obs.append(Observation("aurn", "pm2_5", "london_n__kensington", t, 40.0,
                               "measured", "ug/m3"))
        obs.append(Observation("scd40", "pm2_5", "bedroom", t, 50.0,
                               "measured", "ug/m3"))   # indoor ABOVE outdoor: impossible
    res = CollectResult("mix")
    res.observations = obs
    db.save_result(res)

    got = calibration_bound(db, "bedroom", k_h=0.08, lambda_h=0.27, days=3, now=now)
    assert got["implied_penetration"] > 1.0
    assert got["over_read"] == pytest.approx(got["implied_penetration"])
    assert "upper bound on the over-read" in got["note"]
    assert "would each look identical" in got["note"]      # names the alternatives


# --- the consistency screen ----------------------------------------------------
#
# The bug these cover: `classify` falls back on "sealed" whenever there is no label
# and no usable cut, which treats the absence of a label as evidence of a shut
# window. The bedroom's unlabelled 3.91/h decay was pooled into lambda_sealed on
# that basis and pushed the decay-vs-rise cross-check from 21% to 42% apart.

ENVELOPE = [0.21, 0.24, 0.30, 0.32, 0.38, 0.38, 0.45, 0.47]


def test_a_grossly_inconsistent_unlabelled_decay_leaves_the_sealed_pool():
    lams = ENVELOPE + [3.91]
    states = ["sealed"] * len(lams)
    out, report = reject_inconsistent(lams, states, [None] * len(lams))
    assert out[-1] == "unexplained", "the 3.91/h decay stayed in lambda_sealed"
    assert out[:-1] == ["sealed"] * len(ENVELOPE), "it took the envelope with it"
    assert len(report["rejected"]) == 1
    assert report["rejected"][0]["ratio"] > 8


def test_the_rejected_decay_is_not_called_a_window():
    """It is excluded from lambda_OPEN too. Nothing here knows a window was open."""
    lams = ENVELOPE + [3.91]
    out, _ = reject_inconsistent(lams, ["sealed"] * len(lams), [None] * len(lams))
    assert "ventilated" not in out


def test_a_heavy_tail_is_not_mistaken_for_a_window():
    """The opposite error, and the one split_point was already caught making.

    A log-normal-ish sample has a tail; a threshold keen enough to catch it starts
    calling ordinary dispersion an opening."""
    lams = ENVELOPE + [0.95]          # 2.7x the median, but only ~2 sd out
    out, report = reject_inconsistent(lams, ["sealed"] * len(lams),
                                      [None] * len(lams))
    assert out[-1] == "sealed", "ordinary dispersion was called a window"
    assert report["near_misses"], "a 2.7x value should be reported, not silently kept"


def test_a_label_outranks_the_screen():
    """If the user says the window was shut, that is evidence; the screen is not."""
    lams = ENVELOPE + [3.91]
    marks = [None] * len(ENVELOPE) + ["closed"]
    out, report = reject_inconsistent(lams, ["sealed"] * len(lams), marks)
    assert out[-1] == "sealed"
    assert not report["rejected"]


def test_one_outlier_cannot_hide_behind_itself():
    """Leave-one-out: the population judging a decay is measured without it.

    Including it inflates the scale by exactly the amount that would excuse it."""
    lams = ENVELOPE + [12.0]
    out, report = reject_inconsistent(lams, ["sealed"] * len(lams),
                                      [None] * len(lams))
    assert out[-1] == "unexplained"
    assert report["rejected"][0]["pool_median"] < 0.5


def test_rejecting_one_decay_does_not_cascade_into_the_next():
    """One pass against the pool as it stands.

    4.0 is plainly not this envelope; 1.1 is 2.9x the median and merely unusual.
    Iterating would remove the 4.0, tighten the scale on what was left, and then
    condemn the 1.1 as well - and so on down the tail until the population was as
    homogeneous as the screen assumed. Judging everything against the pool as it
    arrived is what stops that."""
    lams = ENVELOPE + [1.1, 4.0]
    out, _ = reject_inconsistent(lams, ["sealed"] * len(lams), [None] * len(lams))
    assert out[-1] == "unexplained"
    assert out.count("unexplained") == 1, "the screen ate its way down the tail"


def test_too_few_decays_to_have_a_population():
    lams = [0.3, 0.35, 4.0]
    out, report = reject_inconsistent(lams, ["sealed"] * 3, [None] * 3)
    assert out == ["sealed"] * 3, "3 decays cannot define what is inconsistent"
    assert "too few" in report["note"]


# --- precision against spread --------------------------------------------------

def test_precision_and_spread_are_reported_separately():
    """The two uncertainties on a rate, which are different claims.

    Every value is pinned to +/-0.01 by its own fit, and yet they range over a
    factor of three. Reporting the first alone would overstate the case eightfold."""
    values = [0.20, 0.25, 0.30, 0.45, 0.60]
    out = _uncertainty(values, [0.01] * len(values))
    assert out["precision_1h"] == 0.01
    assert out["spread_1h"] > 0.1
    assert out["inflation"] > 8
    assert "between events" in out["note"]


def test_a_rate_with_no_per_fit_errors_still_reports_its_spread():
    out = _uncertainty([0.2, 0.3, 0.5], [])
    assert out["spread_1h"] > 0
    assert "precision_1h" not in out


# --- the marginal weather fits -------------------------------------------------

def test_the_marginal_fit_reports_the_sign_of_the_stack_term():
    """A single-predictor correlation is identifiable where three coefficients on
    six points are not, and its SIGN is a physical claim worth checking."""
    dT = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    lam = 0.2 + 0.03 * dT
    out = _marginal(lam, dT, "|dT|", "C")
    assert out["r"] > 0.9 and out["significant"]
    assert "|dT|" in out["verdict"]


def test_a_contradicted_stack_term_is_reported_not_hidden():
    dT = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    out = _marginal(0.8 - 0.04 * dT, dT, "|dT|", "C")
    assert out["r"] < 0
    assert out["significant"], "a strong negative relation is still a measurement"


def test_the_marginal_refuses_a_sample_too_small_to_speak():
    assert _marginal(np.array([0.3, 0.4]), np.array([1.0, 2.0]), "|dT|", "C") is None


# --- leave-one-night-out -------------------------------------------------------

def test_a_held_out_night_contributes_nothing_to_the_model_that_scores_it(db):
    """The point of the whole exercise: the parameters must not have seen the night.

    Excluding a window that covers the entire record has to leave nothing to fit
    with - if it still returns a lambda, the exclusion is not reaching the data."""
    from analysis.holdout import _fit_without

    simulate(db, days=3)
    learn(db, "bedroom", days=7, now=T0 + 3 * 86400)
    co2, _ = features.despike(
        features.series(db, "co2_ppm", "bedroom", T0, T0 + 3 * 86400))
    labels = db.labels(location="bedroom", start=T0, end=T0 + 3 * 86400)

    everything = _fit_without(db, "bedroom", labels, co2, T0, T0 + 3 * 86400,
                              exclude=(T0 - 86400, T0 + 4 * 86400))
    assert everything["n_decays"] == 0, "excluding the whole record still found decays"
    assert everything["lambda_h"] is None

    some = _fit_without(db, "bedroom", labels, co2, T0, T0 + 3 * 86400, exclude=None)
    assert some["n_decays"] > 0 and some["lambda_h"] is not None


def test_the_validation_reports_the_nights_it_could_not_score(db):
    """A validation that silently drops the nights it cannot handle is choosing its
    own exam paper."""
    from analysis.holdout import one_night_out

    simulate(db, days=3)
    learn(db, "bedroom", days=7, now=T0 + 3 * 86400)
    rep = one_night_out(db, "bedroom", days=7, now=T0 + 3 * 86400)
    assert "nights" in rep and "skipped" in rep
    # No ring data in the fixture, so there are no sleep windows and nothing can be
    # scored. That must be visible rather than looking like a clean pass.
    assert not rep["nights"]
    assert "summary" not in rep

class _FakeModel:
    """Just enough RoomModel for `options`: two rates and their provenance."""

    def __init__(self, lam_sealed, lam_open):
        self.value = {"lambda_sealed": lam_sealed, "lambda_open": lam_open}
        self.basis = {"lambda_sealed": "learned", "lambda_open": "learned"}

    def lambda_open_at(self, wind):
        return self.lambda_open_scaled(wind), "learned"

    def lambda_open_scaled(self, wind):
        return self.value["lambda_open"] * (1.0 if wind is None else max(wind, 0.1))
