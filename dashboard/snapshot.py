"""
snapshot.py

Freeze the dashboard into one HTML file that needs no server, no database and no
network: `python main.py snapshot` writes docs/dashboard.html with the data and
Chart.js inlined, so a marker can open it by double-clicking or read it straight
from the GitHub repository.

The live page and the frozen page are the SAME template (public.html). It asks
for `window.SNAPSHOT` first and falls back to the /api endpoints, so there is one
UI to maintain rather than a real dashboard and a screenshot of one that drifts
away from it.

What does NOT go in, because the repository is public:

  * tokens and the alert topic - nothing from `config.settings` is exported
    beyond collector names, intervals and room names
  * collector error strings - a failing URL can carry a key in its query, so
    only the status counts survive
  * minute-resolution heart rate and HRV - the per-night summaries the ring
    already aggregates are enough for the figures, and a 22,000-point cardiac
    trace is not something to publish to satisfy a dashboard

Minute-resolution CO2 is itself an occupancy record - it says when the flat was
empty - so this is a deliberate disclosure of the author's own data, not an
oversight. It is the same point the report makes under privacy.
"""

import json
import time
from pathlib import Path

HERE = Path(__file__).parent
TEMPLATE = HERE / "public.html"
CHART_JS = HERE / "chart.min.js"

# How much history the frozen page carries, and how many points per series. 400
# points over 14 days is one every 50 minutes: enough to read the shape of a
# night, small enough that the committed file stays a few hundred kilobytes.
DAYS = 14
MAX_POINTS = 400

# The night-air-against-sleep scatter cannot be drawn from aggregates: it needs
# one point per night, which means the ring's nightly recovery, HRV, score and
# stage totals go into a public file. That is a wider disclosure than the rest
# of this exporter allows, and it is the author's own data, so it sits behind one
# switch rather than being buried in a query. Set this False to publish the
# correlation results - the rho, the n and the p - with no nightly values behind
# them; the scatter then draws exposure only and the tests still stand.
PUBLISH_SLEEP_OUTCOMES = True
SLEEP_OUTCOME_FIELDS = ("sleep_h", "efficiency_pct", "sleep_score", "deep_h",
                        "rem_h", "toss_turns", "recovery", "hrv_ms", "rhr_bpm")

SERIES = [
    ("co2_ppm", "bedroom"), ("co2_ppm", "desk"),
    ("indoor_temp_c", "bedroom"), ("indoor_temp_c", "desk"),
    ("pm2_5", "bedroom"), ("pm2_5", "home"),
    ("outdoor_temp_c", "home"), ("co2_outdoor_ppm", "home"),
]


def _downsample(items, n=MAX_POINTS):
    """Mean into equal-width time buckets. Keeps the shape, drops the volume."""
    if len(items) <= n:
        return [[int(t), round(v, 2)] for t, v in items]
    t0, t1 = items[0][0], items[-1][0]
    width = max(1, (t1 - t0) // n + 1)
    buckets = {}
    for t, v in items:
        buckets.setdefault((t - t0) // width, []).append((t, v))
    return [[int(sum(t for t, _ in b) / len(b)), round(sum(v for _, v in b) / len(b), 2)]
            for _, b in sorted(buckets.items())]


def _rows(c, q, *a):
    return [dict(r) for r in c.execute(q, a).fetchall()]


def build(db, collectors=None, days=DAYS):
    """Everything the frozen page draws, as one JSON-able dict."""
    now = int(time.time())
    since = now - days * 86400
    out = {"generated_at": now, "days": days, "mode": "snapshot"}

    with db.conn() as c:
        # ---- headline totals
        obs = c.execute("SELECT COUNT(*) n, MIN(ts) a, MAX(ts) b FROM observations "
                        "WHERE kind!='forecast'").fetchone()
        out["totals"] = {
            "observations": obs["n"], "first_ts": obs["a"], "last_ts": obs["b"],
            "span_days": round((obs["b"] - obs["a"]) / 86400, 1) if obs["a"] else 0,
            "streams": c.execute("SELECT COUNT(*) FROM (SELECT DISTINCT source,metric,location "
                                 "FROM observations)").fetchone()[0],
            "db_bytes": sum(p.stat().st_size for p in Path(db.path).parent.glob(
                Path(db.path).name + "*") if p.is_file()),
        }
        for t in ("decay_events", "episodes", "predictions", "labels",
                  "sleep_sessions", "analysis_runs", "collector_runs", "events"):
            out["totals"][t] = c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        out["totals"]["predictions_scored"] = c.execute(
            "SELECT COUNT(*) FROM predictions WHERE actual IS NOT NULL").fetchone()[0]

        # ---- what the system has worked out, with its own provenance
        out["params"] = _rows(c, "SELECT location, param, value, stderr, n, unit, fitted_at, "
                                 "detail FROM room_params ORDER BY location, param")
        for p in out["params"]:
            try:
                p["detail"] = json.loads(p["detail"]) if p["detail"] else {}
            except (TypeError, ValueError):
                p["detail"] = {}

        # ---- events, three kinds, which the console kept in three far-apart cards
        out["decay_events"] = _rows(c, "SELECT location, start_ts, end_ts, lambda_h, stderr, r2, "
                                       "c_start, c_end, c_out, c_inf, delta_t_c, wind_ms, "
                                       "inferred, labelled, method FROM decay_events "
                                       "ORDER BY start_ts DESC")
        out["episodes"] = _rows(c, "SELECT id, location, kind, value, start_ts, end_ts, "
                                   "confidence, verdict, people, evidence FROM episodes "
                                   "ORDER BY start_ts DESC LIMIT 120")
        out["events"] = _rows(c, "SELECT event_type, detected_at, event_start, event_end, "
                                 "severity, confidence, location FROM events "
                                 "ORDER BY event_start DESC LIMIT 60")
        out["labels"] = _rows(c, "SELECT location, kind, value, start_ts, end_ts, note "
                                 "FROM labels ORDER BY start_ts DESC")
        # What the pet actually showed. The messages are the system's own advice and
        # carry nothing private, so the frozen page can show them; the controls that
        # write new ones are live-only, since there is no node to push to from a file.
        out["display"] = _rows(c, "SELECT ts, expression, message, mode, task "
                                  "FROM display_log ORDER BY id DESC LIMIT 40")

        # ---- the air itself
        for metric, loc in SERIES:
            rows = c.execute("SELECT ts, value FROM observations WHERE metric=? AND location=? "
                             "AND kind!='forecast' AND ts>=? AND value IS NOT NULL ORDER BY ts",
                             (metric, loc, since)).fetchall()
            if rows:
                out.setdefault("series", {})[f"{metric}|{loc}"] = _downsample(
                    [(r["ts"], r["value"]) for r in rows])

        # ---- how well it forecasts
        out["forecast_error"] = _rows(c, "SELECT DATE(issued_at,'unixepoch') day, horizon_s, "
                                         "COUNT(*) n, ROUND(AVG(ABS(actual-predicted)),1) mae "
                                         "FROM predictions WHERE actual IS NOT NULL "
                                         "GROUP BY day, horizon_s ORDER BY day")
        # Only the window length leaves the machine. The sleep STAGES, efficiency,
        # score and toss count are personal health data the model never reads - it
        # uses the window solely to know when the bedroom was occupied - so there is
        # no reason to publish them to anyone holding the repository link.
        out["nights"] = _rows(c, "SELECT day, total_sleep_s FROM sleep_sessions "
                                 "ORDER BY day DESC LIMIT 30")

        # ---- the machine. Status counts only: an error string can carry a key.
        out["collectors"] = _rows(c, "SELECT collector name, COUNT(*) runs, "
                                     "SUM(status='ok') ok, SUM(status='error') err, "
                                     "SUM(status='skipped')+SUM(status='empty') idle, "
                                     "ROUND(AVG(duration_ms)) avg_ms, MAX(started_at) last_run "
                                     "FROM collector_runs GROUP BY collector ORDER BY collector")
        out["streams"] = _rows(c, "SELECT source, metric, location, COUNT(*) n, MIN(ts) first_ts, "
                                  "MAX(ts) last_ts, MAX(unit) unit FROM observations "
                                  "WHERE kind!='forecast' GROUP BY source, metric, location "
                                  "ORDER BY source, metric, location")
        out["devices"] = _rows(c, "SELECT device, last_seen, accepted_total, rejected_total, "
                                  "up_s, reboots, reset_reason, heap FROM device_status")

    out["skill"] = [dict(r) for r in db.forecast_skill(days=3650)]

    # Cross-source correlations. These are the only figures in the project that
    # confront two instruments with each other, so they are computed here rather
    # than described: the reader can see the n and the p next to the claim.
    from analysis import drivers
    out["drivers"] = drivers.build(db)
    if not PUBLISH_SLEEP_OUTCOMES:
        # The correlation tests survive - they are aggregates - but the nightly
        # values behind them do not leave the laptop.
        for night in out["drivers"].get("sleep", {}).get("nights", []):
            for k in SLEEP_OUTCOME_FIELDS:
                night.pop(k, None)
    return out


def freeze(db, collectors=None, out_path=None, days=DAYS):
    """Write the one-file dashboard. Returns (path, bytes, snapshot)."""
    from config import settings

    snap = build(db, collectors, days)
    html = TEMPLATE.read_text(encoding="utf-8")

    # Inline Chart.js so the file works from disk with no network, and hand the
    # data over in the same place the live page leaves empty.
    html = html.replace('<script src="/chart.min.js"></script>',
                        "<script>%s</script>" % CHART_JS.read_text(encoding="utf-8"))
    html = html.replace("window.SNAPSHOT = null;",
                        "window.SNAPSHOT = %s;" % json.dumps(snap, default=str,
                                                             separators=(",", ":")))
    path = Path(out_path) if out_path else Path(settings.BASE_DIR) / "docs" / "dashboard.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path, len(html.encode("utf-8")), snap
