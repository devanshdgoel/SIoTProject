"""
states.py

Empty on purpose, and kept as a signpost rather than deleted.

The original plan put the pet's state machine on the host: this module would
hold the expressions, the thresholds between them and the hysteresis. None of
that ended up here, because the node has to keep a face on the screen when the
host is unreachable, and a state machine that only exists on the host leaves a
blank display during exactly the outages a person would notice.

Where it actually lives now:
  analysis/analysis_human.py   picks the expression and writes the message
  config/settings.py           EXPRESSIONS, the list both sides agree on
  firmware/.../esp32_scd40.ino currentExpr(), the node's local fallback
  firmware/.../pet_face.h      how each expression is drawn
"""
