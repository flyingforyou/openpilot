"""The steering angle the HW1 EPAS will take at a given speed, and a cap just under it.

Past that angle the EPAS does not trim the request: it rejects it (EAC_ERROR_HIGH_ANGLE_REQ, eacStatus
ACTIVE -> INHIBITED) and lets go of the wheel, which then unwinds at 200 deg/s in the middle of the bend.
On 12/07 (0308 seg 7) that happened on an interchange loop at 63 km/h, -49.7 deg asked, and the driver
had half a second to catch a car already drifting wide. A capped command undershoots the bend instead:
the car runs a little wide with the wheel still held, controlsd sees the command limited and raises
steerSaturated, and the driver takes over from a car that is still turning.

The limit is not lateral acceleration. The planner's 4.0 m/s^2 cap is legal on a banked road up to
4.0 + g*roll (4.65 there), and the EPAS knows nothing of roll; and at lower speed it rejects at a
smaller lateral acceleration than at higher speed. It behaves like a table of the wheel's *actual*
angle by speed. Every HIGH_ANGLE_REQ exit while engaged (7214 segments; all from this car), as
km/h: command / actual angle at the exit, against the largest actual angle the EPAS held within
0.75 km/h with a command it accepted and kept for at least 1 s afterwards:

    43.9: 84.8 / 75.9  (held 73.2)       54.0: 63.6 / 58.2, 68.7 / 54.4  (held 51.9)
    44.2: 90.1 / 86.8  (held 73.2)       54.5: 64.5 / 58.9  (held 51.6)
    53.7: 72.9 / 61.7  (held 51.9)       62.7: 49.7 / 45.4  (held 42.1)

By the command the two overlap (89 deg was accepted at 43-44 km/h -- with the driver holding the
wheel back at 70); by the actual angle every rejection sits above everything held. So the table is
fitted to the held actual angles: it never cuts below any of the 470k accepted-and-held frames over
15 deg, and it sits under every rejected command. Where it trims a held command (361 frames, at most
9.2 deg) the wheel was lagging the command or the driver was holding it back.

Below 36 km/h it does not apply: the EPAS held 118 deg at 36 km/h and 198 at 29, with rejections
mixed in, and a wheel let go at town speed is the lesser problem. 39-46 km/h is where the two sides
are closest (80 held at 45.5, 75.9 rejected at 43.9): there the table follows what was held. Above
63 km/h no rejection has been seen; the table follows the held maximum with a margin, so it never
binds on anything this car has driven. Speeds outside the table hold the end value.
"""
import numpy as np

# km/h -> deg
ENVELOPE_KPH = (36.0, 38.0, 39.0, 41.0, 42.0, 43.0, 44.0, 46.0, 47.0, 54.0, 63.0, 70.0, 78.0)
ENVELOPE_DEG = (360.0, 120.0, 104.0, 96.0, 93.0, 84.0, 80.0, 80.0, 74.0, 60.0, 46.0, 40.0, 38.0)
ENVELOPE_ENABLED = True


def max_angle(v_ego: float) -> float:
  """Largest |steering angle| to command at v_ego (m/s), deg."""
  return float(np.interp(v_ego * 3.6, ENVELOPE_KPH, ENVELOPE_DEG))


def clip_angle(angle_deg: float, v_ego: float) -> float:
  if not ENVELOPE_ENABLED:
    return angle_deg
  lim = max_angle(v_ego)
  return float(np.clip(angle_deg, -lim, lim))
