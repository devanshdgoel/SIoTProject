"""
display.py

Empty on purpose, and kept as a signpost rather than deleted.

Drawing was meant to happen here and be pushed to the node as a bitmap. It is
done on the node instead: a 128x64 frame is a kilobyte, and sending one every
few seconds over WiFi would have cost more power and more airtime than sending
the handful of bytes the node needs to draw it itself.

Where it actually lives now:
  firmware/.../pet_face.h       the faces
  firmware/.../esp32_scd40.ino  oledRender(), drawInfoScreen()
  dashboard/public.html         drawFace(), the same six expressions in SVG so
                                the dashboard shows what the node is showing
"""
