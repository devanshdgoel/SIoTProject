"""
base.py

Shared collector contract. Every collector exposes `collect(db=None) -> CollectResult`
(and optionally `backfill(days, db=None)`), so main.py, tests and the analysis
layer treat all sources identically.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import requests


class CollectorError(Exception):
    """Source reachable but the response was unusable."""


class NotConfigured(Exception):
    """Credentials / hardware missing; the run is logged as 'skipped', not as a failure."""


@dataclass
class Observation:
    """One number, with everything needed to know what it means later.

    The three timestamps are deliberately separate and none of them substitutes
    for another. `ts` is when the value APPLIES - the instant the air was that
    stuffy, or the hour a forecast describes. `issued_at` is when a forecast was
    made, which is what makes scoring it afterwards honest. `retrieved_at` is
    when this process happened to fetch it, which matters only for debugging a
    source that serves stale data.

    `kind` keeps measured air apart from modelled and forecast air for good.
    Nothing downstream has to guess whether a 2 p.m. value was observed at 2
    p.m. or predicted at breakfast, and no analysis can accidentally fit a model
    to its own output.
    """
    source: str
    metric: str
    location: str
    ts: int                      # time the value applies to (UTC unix s)
    value: float | None
    kind: str                    # measured | modelled | forecast
    unit: str = ""
    issued_at: int = 0           # forecasts only
    quality: str = "ok"
    retrieved_at: int = field(default_factory=lambda: int(time.time()))


@dataclass
class CollectResult:
    """Everything one collection produced, handed to storage in one piece.

    Most sources only fill `observations`. The other lists exist because a few
    return things that are not single numbers - a ring sleep session has a
    start, an end and a dozen fields that belong together, and the node's
    overflow counters are about the SENSOR rather than the air. Returning them
    alongside, rather than flattening them into observations, keeps each one
    stored as the shape it actually is.

    `raw` is the untouched payload, kept so a parsing decision made months ago
    can be re-checked against what the API really sent.
    """
    source: str
    observations: list = field(default_factory=list)
    sleep_sessions: list = field(default_factory=list)
    overflow_status: list = field(default_factory=list)
    overflow_alerts: list = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    def n_rows(self):
        return (len(self.observations) + len(self.sleep_sessions)
                + len(self.overflow_status) + len(self.overflow_alerts))


def get_json(url, params=None, headers=None, retries=3, timeout=30):
    """GET with exponential backoff, retrying only what retrying can fix.

    A 429 or a 5xx means the server is busy or broken, and waiting helps. A 404
    or a 401 means the request itself is wrong, and repeating it three times
    just annoys the API and delays the real error by seven seconds - so those
    raise at once. Network errors and timeouts are retried on the assumption
    that home WiFi is the least reliable part of this system, which it is.

    Backoff is 1 s, 2 s, 4 s.
    """
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r.json()
        except requests.HTTPError as e:
            last = e
            code = e.response.status_code if e.response is not None else 0
            if 400 <= code < 500 and code != 429:
                raise
        except (requests.ConnectionError, requests.Timeout) as e:
            last = e
        time.sleep(2 ** attempt)
    raise CollectorError(f"{url} failed after {retries} attempts: {last}")


def iso_to_unix(s):
    """Parse '2026-10-29T22:00Z' / ISO-8601 (naive = UTC) to unix seconds; None passthrough."""
    if not s:
        return None
    dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def run_collector(name, fn, db):
    """Run one collection, persist it, and log what happened. Never raises.

    This is the only place a collector's exceptions are caught, and it has to
    swallow all of them: main.py runs each collector on its own thread in an
    unsupervised loop, so an exception escaping here would silently kill that
    source for the rest of the run and nobody would notice until the data was
    missing a week later.

    The three outcomes are different things, not shades of failure. "skipped"
    is a source that was never configured - no token, no hardware - and is not
    a fault. "error" is a source that should have worked and did not. "empty"
    is the subtle one, below.
    """
    t0 = time.time()
    ms = lambda: (time.time() - t0) * 1000  # noqa: E731
    try:
        result = fn(db)
        db.save_result(result)
        # "ok" with nothing stored is how a ten-hour outage stayed invisible. The
        # scd40 backend drains an in-memory queue, so a node that has fallen off the
        # network produces a perfectly successful run every minute, for ever, and
        # collector_runs - the only per-run health record kept - had no value that
        # could distinguish that from a quiet minute. It still is not an error (a
        # single empty minute is normal), but it has to be countable.
        n = result.n_rows()
        status = "ok" if n else "empty"
        db.log_run(name, t0, ms(), status, n)
        return status, n, None
    except NotConfigured as e:
        db.log_run(name, t0, ms(), "skipped", 0, str(e))
        return "skipped", 0, str(e)
    except Exception as e:  # noqa: BLE001 - a collector must never kill the scheduler
        err = f"{type(e).__name__}: {e}"[:500]
        db.log_run(name, t0, ms(), "error", 0, err)
        return "error", 0, err
