"""The steering angle the HW1 EPAS will take at a given speed, and a cap just under it.

Past that angle the EPAS does not trim the request: it rejects it (EAC_ERROR_HIGH_ANGLE_REQ, eacStatus
ACTIVE -> INHIBITED) and lets go of the wheel, which then unwinds at 200 deg/s in the middle of the bend.
On 12/07 (0308 seg 7) that happened on an interchange loop at 63 km/h, -49.7 deg asked, and the driver
had half a second to catch a car already drifting wide. A capped command undershoots the bend instead:
the car runs a little wide with the wheel still held, controlsd sees the command limited and raises
steerSaturated, and the driver takes over from a car that is still turning.

The limit is not lateral acceleration. The planner's 4.0 m/s^2 cap is legal on a banked road up to
4.0 + g*roll (4.65 there), and the EPAS knows nothing of roll; and at lower speed it rejects at a
smaller lateral acceleration than at higher speed. It behaves like an angle-by-speed table. Every
HIGH_ANGLE_REQ exit while engaged in the logs (7214 segments, both cars), command at the exit:

    44 km/h  84.8, 90.1      54 km/h  63.6, 64.5 (and 70.3 -> err 8)      63 km/h  49.7

and the most it ever held with the command accepted, engaged, by speed (p99.99 / max):
44-48 km/h 78.6 / 88.8, 52-56 54.8 / 65.8, 60-64 43.6 / 44.7, 68-72 31.4 / 38.9, 76-80 35.9 / 37.3.

The cap sits ~6% under the lowest rejection at each speed it was seen at. Below 36 km/h it does not
apply: rejections there (150-182 deg at 29-31 km/h) overlap the turns the EPAS took (p99.9 154, max
198 at 28-32 km/h), so no single angle separates them, and a wheel let go at town speed is the lesser
problem. Above 63 km/h no rejection has been seen; the cap follows the held maximum there so it never
binds on anything this car has driven. Speeds outside the table hold the end value.
"""
import numpy as np

# km/h -> deg
ENVELOPE_KPH = (36.0, 40.0, 44.0, 54.0, 63.0, 70.0, 78.0)
ENVELOPE_DEG = (360.0, 100.0, 80.0, 60.0, 46.0, 40.0, 38.0)
ENVELOPE_ENABLED = True


def max_angle(v_ego: float) -> float:
  """Largest |steering angle| to command at v_ego (m/s), deg."""
  return float(np.interp(v_ego * 3.6, ENVELOPE_KPH, ENVELOPE_DEG))


def clip_angle(angle_deg: float, v_ego: float) -> float:
  if not ENVELOPE_ENABLED:
    return angle_deg
  lim = max_angle(v_ego)
  return float(np.clip(angle_deg, -lim, lim))
