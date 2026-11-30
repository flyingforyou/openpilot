"""Let the car pick up speed while it moves out from behind a car, not only once it has.

During a lane change the car in the lane being left stays leadOne until the car is ~2.5 m across:
over the 18 overtakes since 10/31 with nothing ahead in the new lane, it was still the lead for the
first ~3 s of a ~5 s change, and the command sat at +0.02-0.05 m/s^2 the whole time -- holding its
speed -- before it climbed to +0.9 as the lead finally let go. A driver who has checked the lane
starts accelerating as the wheel goes over.

Closed loop over the 50 overtaking lane changes since 10/31 (lead under 70 m before, room above the
target): speed gained 3 s after the start +0.2 -> +1.2 km/h median, 6 s after +2.9 -> +4.4, 13
of 50 picking up >= 1 km/h earlier, with no case of harder braking or a shorter headway. Starting
at 0.3 s instead added two such cases -- the 1.1 s change into a slower lane in 0235 seg 13 braked
-2.68 -- for no more speed, so the ramp starts at 0.8 s.

So while a lane change is under way into a lane the side-lead check calls clear, the command is
allowed up toward what the cruise target alone would ask for, ramping in over RAMP_S. Only toward
it -- it never lowers a command -- and only while the lead being left is at least MIN_HEADWAY_S
ahead, not braking, and still at least KEEP_HEADWAY_S ahead after LOOKAHEAD_S of the extra
acceleration if the change were abandoned and it stayed in our lane.

11/30 (drives 0x2d9-0x2ef, "after a lane change into an empty lane it is slow to pick up"): two
things kept the boost off in exactly the overtakes it was written for.
  - It used to refuse any lead slower than us by more than 1 m/s -- "being caught, not left". But
    passing a slower car is the usual reason to change lanes: 02e0 seg 86 sat at +-0 for 3.5 s
    overtaking a car 6 km/h slower. The look-ahead above already asks the real question (would we
    still be KEEP_HEADWAY_S behind it if the change were called off), so that gate is gone.
  - The car being left stays leadOne until the vision model lets go of it, which in 5 of 8 recent
    overtakes was ~1 s after it was already a whole lane (> 3 m) to the side. A lead more than
    LEFT_Y to the side during the change is the one being left, and does not hold the boost back.
Closed loop over the 43 lane changes out from behind a lead in 0250-0266 and 0x2d9-0x2ef: speed 6 s
after the start -2.3 -> -0.1 km/h (median), brake applications 31 -> 31. One case braked harder,
026f seg 25: -1.87 -> -2.36, a car 24 km/h slower turning up 120 m ahead in the new lane after the
car had picked up speed; the side-lane radar had not seen it, so no target-lane rule reaches it.

Same drives, after the boost: in 0261 seg 15 the change ended 11 m behind a car in the new lane only
5 km/h faster than us. The side radar had it (leadLeft, 9.8 m) from 1.5 s into the change, but the
target-lane check only refused slower cars, so the boost carried on to +0.6 and the planner then
braked -0.6 for 3 s to open the gap -- accelerating only to brake. A car in the lane being entered
now gets the same room check as the lead being left, whatever its speed. Closed loop over the same
43: changes with a >1 m/s^2 fall in the plan within a second 16 -> 13 (02e2 seg 27 -1.25 -> -0.16,
0261 seg 15 -1.30 -> -0.53), brake applications 30 -> 30; speed 6 s after the start -0.0 -> -0.7
km/h median, the speed that used to be braked away again. Only the look-ahead decides it: dropping
the 1 s headway floor for the target lane changed none of the 43.
"""
import numpy as np

START_S = 0.8          # into the lane change before anything changes
RAMP_S = 1.5           # to full weight
TARGET_TAU_S = 2.0     # the cruise target is closed at (v_cruise - v) / TARGET_TAU_S
MIN_HEADWAY_S = 1.0
MIN_GAP_M = 15.0
MAX_LEAD_DECEL = -0.5  # m/s^2; a lead braking harder than this keeps the change honest
LOOKAHEAD_S = 3.0
KEEP_HEADWAY_S = 0.8
# A slower car already in the lane being entered means braking behind it shortly; building speed
# first only makes that harder. Closed loop, 0235 seg 13: the change was 1.1 s, a car 23 km/h slower
# sat 59 m up the new lane, and the extra +0.4 carried on through the planner into -2.68 braking
# where the plain run braked at -1.47.
TARGET_LANE_SLOWER_M = 100.0


def free_accel(v_ego, v_cruise, a_max):
  return float(np.clip((v_cruise - v_ego) / TARGET_TAU_S, 0.0, a_max))


def room_ahead(v_ego, d, v_lead, a):
  """At least MIN_HEADWAY_S behind a car d m ahead now, and KEEP_HEADWAY_S after LOOKAHEAD_S of accelerating at a."""
  t = LOOKAHEAD_S
  v_end = v_ego + a * t
  d_end = d + v_lead * t - (v_ego * t + 0.5 * a * t * t)
  return d >= max(MIN_HEADWAY_S * v_ego, MIN_GAP_M) and d_end >= KEEP_HEADWAY_S * v_end


def target_lane_ok(v_ego, side_lead, a=0.0):
  """The lane being entered: no slower car within TARGET_LANE_SLOWER_M, and room behind whatever is
  there -- a car only a little faster than us but close is still one we would be on top of."""
  if side_lead is None or not side_lead.present:
    return True
  d, v_lead = float(side_lead.dRel), float(side_lead.vLead)
  if d < TARGET_LANE_SLOWER_M and v_lead < v_ego:
    return False
  return room_ahead(v_ego, d, v_lead, a)


LEFT_Y = 2.0           # m to the side: during a lane change a lead this far over is the car being left


def lead_ok(v_ego, lead, a):
  if not lead.present or abs(float(getattr(lead, 'yRel', 0.0))) > LEFT_Y:
    return True
  if float(lead.aLeadK) < MAX_LEAD_DECEL:
    return False
  # if the change were called off and it stayed in front of us
  return room_ahead(v_ego, float(lead.dRel), float(lead.vLead), a)


class LaneChangeAccel:
  def __init__(self, dt):
    self.dt = dt
    self.t = 0.0
    self.weight = 0.0

  def reset(self):
    self.t = 0.0
    self.weight = 0.0

  def update(self, a_target, changing, side_clear, v_ego, v_cruise, a_max, lead, side_lead=None):
    """Returns the command to use: a_target, or something between it and the free-road accel."""
    if not changing:
      self.reset()
      return a_target
    self.t += self.dt
    a_free = free_accel(v_ego, v_cruise, a_max)
    if not side_clear or a_free <= a_target or not lead_ok(v_ego, lead, a_free) or not target_lane_ok(v_ego, side_lead, a_free):
      self.weight = 0.0
      return a_target
    # ramps in from START_S, and never jumps back up after a condition drops it to zero
    ramp = float(np.clip((self.t - START_S) / RAMP_S, 0.0, 1.0))
    self.weight = min(ramp, self.weight + self.dt / RAMP_S)
    return a_target + self.weight * (a_free - a_target)
