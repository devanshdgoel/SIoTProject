"""Dashboard API tests.

A real server on a real socket, not a mocked request object. The dashboard's
job is to be correct over HTTP - status codes, headers, JSON shapes - and a
test that calls the handler functions directly would pass while the thing a
browser talks to was broken. Port 0 asks the OS for any free port, so these can
run while the actual dashboard is up.

The database is a temporary file per test and the collectors are fake, so
nothing here touches the real record or makes a network request.
"""

import threading
import time

import pytest
import requests

from collectors.base import CollectResult, Observation
from dashboard.server import create_server
from storage.database import Database


class FakeCollector:
    """Stands in for a real collector: one observation, timestamped now.

    Registered twice in the fixture, once as "fake" and once as "scd40", so one
    class covers both the runnable case and the case the server must refuse.
    """

    SOURCE = "fake"

    @staticmethod
    def collect(db=None):
        r = CollectResult("fake")
        r.observations.append(Observation("fake", "m", "l", int(time.time()), 1.0, "measured"))
        return r


@pytest.fixture
def server(tmp_path):
    db = Database(tmp_path / "d.db")
    srv = create_server(db, {"fake": FakeCollector, "scd40": FakeCollector}, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield db, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


H = {"X-Requested-With": "dashboard"}


def test_state_series_and_run(server):
    """A collector goes from idle to good once it has actually stored something.

    The point is the health verdict, not the row count. "idle" has to mean
    never run and "good" has to mean fresh data arrived, because that
    distinction is the only thing standing between the page and the failure
    this project hit for ten hours: a collector reporting success every minute
    with nothing behind it.
    """
    db, url = server
    s = requests.get(url + "/api/state").json()
    assert {c["name"]: c["health"] for c in s["collectors"]} == {"fake": "idle", "scd40": "idle"}
    assert requests.get(url + "/").text.startswith("<!doctype html>")
    assert requests.post(url + "/api/run/fake", headers=H).json()["status"] == "ok"
    s = requests.get(url + "/api/state").json()
    assert s["collectors"][0]["health"] == "good" and s["storage"]["observations"] == 1
    pts = requests.get(url + "/api/series", params={"metric": "m", "location": "l", "hours": 1}).json()["points"]
    assert len(pts) == 1 and pts[0][1] == 1.0


def test_post_guards_and_display(server):
    """Every way a write should be refused, and the one way it should not.

    The first assertion is the important one. The server binds to 127.0.0.1,
    which keeps the network out but not the browser: any page the user has open
    can POST to localhost. The X-Requested-With header is what stops that, and
    a test that always sent it would never notice if the check were removed.

    The last pair checks that a hand-pushed face is stored with mode "test", so
    it can never later be counted as a decision the system made.
    """
    db, url = server
    assert requests.post(url + "/api/run/fake").status_code == 403                    # no CSRF header
    assert requests.post(url + "/api/run/scd40", headers=H).status_code == 404        # not runnable
    assert requests.post(url + "/api/run/nope", headers=H).status_code == 404
    assert requests.post(url + "/api/display", headers=H, json={"expression": "x", "message": "hi"}).status_code == 400
    assert requests.post(url + "/api/display", headers=H, json={"expression": "happy", "message": "hi"}).status_code == 200
    d = requests.get(url + "/api/state").json()["display"][0]
    assert (d["expression"], d["mode"]) == ("happy", "test")
    assert requests.get(url + "/api/series").status_code == 400                       # missing metric
