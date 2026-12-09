"""
controller.py

Empty on purpose, and kept as a signpost rather than deleted.

This was to be the loop that read the analysis and drove the display. There is
no such loop: the node polls, and the host answers. Every reading the node
uploads gets a reply carrying the expression and the message, so the pet is
updated by the same request that delivers the data and needs no second
connection, no push channel and no open port on the node.

Where it actually lives now:
  collectors/scd40.py           the /ingest handler that answers each batch
  analysis/analysis_human.py    run(), which decides what that answer says
  storage/database.py           set_display() / latest_display(), the handover
                                between the two
"""
