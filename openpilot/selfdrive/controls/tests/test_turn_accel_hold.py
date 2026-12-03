from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.controls.lib import turn_accel_hold as tah
from openpilot.selfdrive.controls.lib.turn_accel_hold import TurnAccelHold, curvature_ahead

DT = 0.05


def model(curv, v=8.0):
  t = np.linspace(0, 10, 33)
  return SimpleNamespace(position=SimpleNamespace(t=t), velocity=SimpleNamespace(x=np.full_like(t, v)),
                         orientationRate=SimpleNamespace(z=np.array([curv(x) * v for x in t])))


def run(hold, a_cmd, v, k_now, k_ahead, n):
  out = None
  for _ in range(n):
    out = hold.update(a_cmd, v, k_now, k_ahead)
  return out


def test_no_turn_leaves_the_command_alone():
  assert run(TurnAccelHold(DT), 1.5, 8.0, 0.002, 0.002, 40) == 1.5


def test_holds_at_the_turns_speed():
  k = 1 / 30.
  v_turn = (tah.LAT_TARGET / k) ** 0.5
  # at the turn's speed: no more than HOLD_ACCEL, reached at ENGAGE_JERK rather than in one step
  h = TurnAccelHold(DT)
  first = h.update(1.5, v_turn, k, k)
  assert first > 1.4
  assert abs(run(h, 1.5, v_turn, k, k, 40) - tah.HOLD_ACCEL) < 1e-6
  # well below it, accelerating toward it is still allowed
  assert run(TurnAccelHold(DT), 1.5, v_turn - 4, k, k, 40) > 1.0


def test_never_raises_or_touches_braking():
  k = 1 / 30.
  for a in (-2.0, -0.3, 0.0, 0.1):
    assert run(TurnAccelHold(DT), a, 10.0, k, k, 40) == a


def test_lets_go_once_the_turn_opens():
  k = 1 / 30.
  h = TurnAccelHold(DT)
  run(h, 1.5, 9.0, k, k, 40)
  # opening: the curvature ahead below OPEN_RATIO of now; the dwell, then RELEASE_JERK back up
  assert run(h, 1.5, 9.0, k, 0.3 * k, int(tah.RELEASE_DWELL / DT) - 1) == tah.HOLD_ACCEL
  assert run(h, 1.5, 9.0, k, 0.3 * k, int(1.5 / tah.RELEASE_JERK / DT) + 2) == 1.5
  assert h.cap is None


def test_a_road_bend_above_max_speed_is_not_its_business():
  assert run(TurnAccelHold(DT), 1.0, tah.MAX_SPEED + 1, 1 / 30., 1 / 30., 40) == 1.0


def test_sees_a_turn_tightening_ahead():
  # the 12/02 turn: 21 /km now, 36 /km 2-3 s later
  m = model(lambda t: 0.021 if t < 2 else 0.036)
  assert abs(curvature_ahead(m) - 0.036) < 1e-3
  assert curvature_ahead(model(lambda t: 0.021 if t < 4 else 0.036)) < 0.022
