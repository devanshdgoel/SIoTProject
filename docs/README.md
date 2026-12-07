# The dashboard, frozen

`dashboard.html` is the project's dashboard with the data already inside it. It
needs no server, no database, no Python and no network connection.

## How to open it

**Download it and double-click.** On this page, click `dashboard.html`, then the
**Download raw file** button (GitHub shows HTML as source code rather than
rendering it, so the Raw view alone will not work). Open the downloaded file in
any browser.

If the repository has GitHub Pages enabled on the `docs/` folder, it is also live
at `https://<user>.github.io/SIoTProject/dashboard.html`.

## What is in it

Five tabs:

| tab | what it shows |
|---|---|
| **Overview** | totals, both rooms now, whether the forecast beats doing nothing, and the CO₂ trace for both rooms |
| **The air** | indoor and outdoor temperature, indoor against outdoor particles, and the ring's sleep nights |
| **Events detected** | every fitted decay as a point and as a table, filterable by class; the episodes the system proposed; the ground truth recorded by hand |
| **What it has learnt** | every parameter the system fitted, with its uncertainty, how many events back it, and whether it is learned, inferred, measured or still on a published default |
| **System** | collector reliability, node uptime, forecast error by day, and every stream in the database |

## How it is produced

```
python main.py snapshot
```

That writes this file from the live database, inlining the data and Chart.js into
the same template the server renders at `/`. There is one dashboard, not a real
one and a screenshot of one that drifts away from it.

## What is deliberately left out

The repository is public, so the exporter omits:

* every token and the alert topic — nothing from `config.settings` is exported
  beyond collector names, intervals and room names
* collector error strings, because a failing URL can carry a key in its query;
  only the status counts survive
* minute-resolution heart rate and HRV — the per-night summaries are enough for
  the figures

Minute-resolution CO₂ is itself an occupancy record: it says when the flat was
empty. Publishing it is a deliberate choice by the author about their own data,
and the same point the report makes under privacy.

## The live version

With the project running, `python main.py dashboard` serves the same page at
`http://127.0.0.1:8000/`, reading the database directly and refreshing as data
arrives. The older engineering console — labelling, pushing a test face to a
node, running a collector by hand — is at `/console`.
