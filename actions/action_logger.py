"""
action_logger.py

Records what the system decided to do about the air, when it decided, who closed the
contact and what the user made of it.

The order of writes is the point. `issue()` is called when the software crosses a
threshold and BEFORE anything moves, carrying the id of the forecast issued in the
same breath. `actuated()` is called when the fan actually turns, naming whether the
node, the host or a person did it. Nothing here can be filled in afterwards without
the timestamps saying so, which is what separates a closed loop from a story about
one.

`latency()` reports the gap between the two. For a node-driven actuator it is the
command path; for a human one it is the cost of keeping a person in the loop, and
that is a number worth reporting rather than hiding.
"""
import time

ACTIONS = ("fan_on", "fan_off", "open_window", "close_window")
ACTUATORS = ("node", "host", "human")
RESPONSES = ("accepted", "completed", "dismissed", "postponed")


def issue(db, location, action, reason=None, co2=None, duty=None,
          prediction_id=None, now=None):
    """Record a decision at the moment it is taken. Returns the new action's id.

    Call this before the actuator moves and before the user is told. The row is the
    system's own account of what it believed and why, written while the outcome is
    still in the future."""
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}; expected one of {ACTIONS}")
    if duty is not None and not 0.0 <= float(duty) <= 1.0:
        raise ValueError(f"duty {duty!r} is not a fraction between 0 and 1")
    now = int(time.time()) if now is None else int(now)
    with db.conn() as c:
        cur = c.execute(
            "INSERT INTO actions (location, action, duty, issued_at, reason, "
            "co2_at_issue, prediction_id) VALUES (?,?,?,?,?,?,?)",
            (location, action, None if duty is None else float(duty), now, reason,
             None if co2 is None else float(co2), prediction_id))
        return int(cur.lastrowid)


def actuated(db, action_id, actuator, now=None, note=None):
    """Record that the thing actually moved, and who moved it.

    `actuator` is 'node' when the ESP32 drove the gate itself, 'host' when the
    laptop commanded a switch over the network, and 'human' when a person closed the
    contact. The report's claim about the control loop rests on this column, so it
    is required rather than inferred."""
    if actuator not in ACTUATORS:
        raise ValueError(f"unknown actuator {actuator!r}; expected one of {ACTUATORS}")
    now = int(time.time()) if now is None else int(now)
    with db.conn() as c:
        c.execute("UPDATE actions SET actuated_at=?, actuator=?, "
                  "note=COALESCE(?, note) WHERE id=?",
                  (now, actuator, note, int(action_id)))


def respond(db, action_id, response, now=None, note=None):
    """Record what the user made of it: accepted, completed, dismissed or postponed.

    A dismissal is evidence, not a failure. Advice nobody acts on is advice that was
    wrong about the moment even when it was right about the air, and a system that
    cannot tell those apart will keep giving it."""
    if response not in RESPONSES:
        raise ValueError(f"unknown response {response!r}; expected one of {RESPONSES}")
    now = int(time.time()) if now is None else int(now)
    with db.conn() as c:
        c.execute("UPDATE actions SET response=?, responded_at=?, "
                  "note=COALESCE(?, note) WHERE id=?",
                  (response, now, note, int(action_id)))


def recent(db, location=None, since=None, limit=50):
    """Actions newest first, for the dashboard and for the write-up."""
    q, args = "SELECT * FROM actions WHERE 1=1", []
    if location:
        q, args = q + " AND location=?", args + [location]
    if since is not None:
        q, args = q + " AND issued_at>=?", args + [int(since)]
    with db.conn() as c:
        return [dict(r) for r in c.execute(
            q + " ORDER BY issued_at DESC LIMIT ?", args + [int(limit)])]


def latency(db, location=None, actuator=None, since=None):
    """How long the gap was between deciding and acting, in seconds.

    Returns {"n", "median", "min", "max", "actuator"}. With actuator='human' this is
    the measured cost of keeping a person in the loop; with 'node' it is the command
    path and should be seconds, so anything larger is worth chasing."""
    rows = [r for r in recent(db, location, since, limit=10_000)
            if r["actuated_at"] is not None
            and (actuator is None or r["actuator"] == actuator)]
    gaps = sorted(r["actuated_at"] - r["issued_at"] for r in rows)
    if not gaps:
        return {"n": 0, "median": None, "min": None, "max": None, "actuator": actuator}
    mid = len(gaps) // 2
    med = gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2.0
    return {"n": len(gaps), "median": float(med), "min": gaps[0], "max": gaps[-1],
            "actuator": actuator}
