"""Hold speed through a tight low-speed turn; accelerate once it unwinds.

On 12/02 (02f4 seg 16) a no-lead left turn from a stop light gained 24 -> 35 km/h inside the turn,
and at 35 km/h the model let go of it mid-turn (desired curvature -28 -> -10 /km while the road still
needed -36): the car ran wide, the driver pushed the wheel in and the wheel swung 116 -> -25 deg.
The same turn on 11/30 and 12/01, held at 25 and 30 km/h, went through cleanly.

Nothing else holds speed there. map_cruise's curve cap is sized for hairpins (3.4 m/s^2, 40 km/h at
this turn's 36 m radius), limit_accel_in_turns still allows +0.9 m/s^2 at 2.6 m/s^2 sideways, and
turn_load_guard only steps in near the EPAS fault load.

Over the 47 engaged low-speed turns since 10/24, by speed gained inside the turn (< 2 / 2-6 / > 6
km/h): the model let go of the turn in 7 % / 18 % / 38 %, the driver pushed the wheel in on 43 / 55 /
62 %. Holding speed is what a human does: accelerate on the way out, not in the middle.

So below MAX_SPEED, in a turn tighter than MIN_CURVATURE (now or LOOKAHEAD_T ahead) that the model
does not see opening up, the command is capped so the car arrives at the speed that turn takes at
LAT_TARGET -- the 2.2-2.5 m/s^2 the clean passes of this turn ran at -- and then holds (HOLD_ACCEL)
rather than going on to the cruise target. Measured from the curvature, not the lateral
acceleration already reached: at 1.5 m/s^2 the 12/02 car was already at 29 km/h. It only lowers the
command and lets go at RELEASE_JERK once the turn opens.

A car that rolls in above the turn's speed is slowed by up to MAX_DECEL (12/04: no stop at the light,
31-32 km/h through the same turn, 3.0 m/s^2, felt like over-steering). Closed loop over 50 turns,
against holding only: peak lateral p90 3.44 -> 3.08 m/s^2, turns above 2.8 19 -> 14, braking added in
8 of 50 by at most 0.57 m/s^2, exit speed unchanged (worst -1.6 km/h); 12/04 31 -> 29 km/h. Gating the
slowing on the car already turning (to stop the plan overcalling) cost most of that and the one case
it looked like overcalling (026f seg 26) was the approach to a 3.3 m/s^2 turn 15 s later.
"""
import numpy as np

MAX_SPEED = 50 / 3.6     # m/s; above this a curve is a road bend, map_cruise's
MIN_CURVATURE = 1 / 60.  # 1/m; wider than this is not a turn
LAT_TARGET = 2.3         # m/s^2 the turn is to be taken at
OPEN_RATIO = 0.7         # the turn is unwinding once the curvature ahead is below this share of now
LOOKAHEAD_T = (0.5, 3.0) # s, the stretch of the model's plan read for the tightest point; the 12/02
                         # turn tightened from 21 to 36 /km over its last 3 s, which 1 s ahead never saw
CATCH_T = 1.5            # s to close the gap to the turn's speed, so it is met without overshooting
HOLD_ACCEL = 0.15        # m/s^2, what is still allowed at the turn's speed
MAX_DECEL = 0.6          # m/s^2 it may slow by when the car comes in above the turn's speed (0: never brakes)
RELEASE_DWELL = 0.5      # s the turn has to stay open before the cap lets go
RELEASE_JERK = 1.5       # m/s^3, how fast the cap lets go
ENGAGE_JERK = 1.5        # m/s^3, how fast it closes in, from the command it finds


def curvature_ahead(model, t=None):
  """Tightest |curvature| the model plans over t (s), 1/m (yaw rate over speed); 0 if it says nothing."""
  ts, v, yr = (np.asarray(a, dtype=float) for a in (model.position.t, model.velocity.x, model.orientationRate.z))
  if len(ts) < 2 or not (len(ts) == len(v) == len(yr)):
    return 0.0
  t = LOOKAHEAD_T if t is None else t
  grid = np.linspace(t[0], t[1], 11)
  return float(np.max(np.abs(np.interp(grid, ts, yr)) / np.maximum(np.interp(grid, ts, v), 1.0)))


class TurnAccelHold:
  def __init__(self, dt):
    self.dt = dt
    self.cap = None    # m/s^2, None when not holding
    self.holding = False
    self.open_t = 0.0

  def reset(self):
    self.cap = None
    self.holding = False
    self.open_t = 0.0

  def update(self, a_cmd, v_ego, curvature_now, curvature_ahead_):
    k_now = abs(curvature_now)
    k = max(k_now, curvature_ahead_)
    turning = v_ego < MAX_SPEED and k > MIN_CURVATURE and curvature_ahead_ > OPEN_RATIO * k_now
    self.open_t = 0.0 if turning else self.open_t + self.dt
    self.holding = turning or (self.cap is not None and self.open_t < RELEASE_DWELL)
    if self.holding:
      if turning:
        v_turn = (LAT_TARGET / k) ** 0.5
        if v_ego <= v_turn:
          target = max(HOLD_ACCEL, (v_turn - v_ego) / CATCH_T)
        else:
          # continuous with the line above at v_turn; slows a car that rolled in too fast
          target = max(-MAX_DECEL, HOLD_ACCEL + (v_turn - v_ego) / CATCH_T)
        cap = a_cmd if self.cap is None else self.cap
        self.cap = float(np.clip(target, cap - ENGAGE_JERK * self.dt, cap + RELEASE_JERK * self.dt))
    elif self.cap is not None:
      self.cap += RELEASE_JERK * self.dt
      if self.cap >= a_cmd:
        self.cap = None
    return a_cmd if self.cap is None else min(a_cmd, self.cap)
