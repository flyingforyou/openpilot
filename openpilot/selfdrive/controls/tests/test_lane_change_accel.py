from types import SimpleNamespace

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.lane_change_accel import (
  KEEP_HEADWAY_S, LEFT_Y, LaneChangeAccel, MIN_HEADWAY_S, RAMP_S, START_S, TARGET_LANE_SLOWER_M,
)

V = 28.0          # ~100 km/h
V_CRUISE = 33.0   # room to go faster
A_MAX = 1.0


def lead(d=40.0, v=V, a=0.0, present=True, y=0.0):
  return SimpleNamespace(present=present, dRel=d, vLead=v, aLeadK=a, yRel=y)


def run(seconds, a_target=0.0, changing=True, side_clear=True, ld=None, side=None):
  lca = LaneChangeAccel(DT_MDL)
  out = a_target
  for _ in range(int(seconds / DT_MDL)):
    out = lca.update(a_target, changing, side_clear, V, V_CRUISE, A_MAX, ld or lead(), side)
  return out, lca


def test_nothing_before_start():
  out, _ = run(START_S - 0.1)
  assert out == 0.0


def test_ramps_up_toward_free_road_accel():
  mid, _ = run(START_S + RAMP_S / 2)
  full, lca = run(START_S + RAMP_S + 0.2)
  assert 0.0 < mid < full
  assert lca.weight == 1.0
  assert full <= A_MAX


def test_never_lowers_a_command():
  out, _ = run(START_S + RAMP_S + 0.2, a_target=1.5)
  assert out == 1.5


def test_off_when_not_changing():
  out, lca = run(3.0, changing=False)
  assert out == 0.0 and lca.weight == 0.0


def test_off_when_the_side_is_not_clear():
  out, _ = run(3.0, side_clear=False)
  assert out == 0.0


def test_off_behind_a_close_or_braking_lead():
  assert run(3.0, ld=lead(d=MIN_HEADWAY_S * V - 1.0))[0] == 0.0
  assert run(3.0, ld=lead(a=-1.0))[0] == 0.0


def test_passing_a_slower_car_is_what_it_is_for():
  # 02e0 seg 86 (11/28): 65 m behind a car 6 km/h slower at 104 km/h; the boost used to stay off
  assert run(3.0, ld=lead(d=65.0, v=V - 1.7))[0] > 0.3


def test_but_not_one_we_would_be_on_top_of_if_the_change_were_called_off():
  # 30 m behind a car 15 km/h slower: three seconds of extra speed would leave less than KEEP_HEADWAY_S
  assert run(3.0, ld=lead(d=30.0, v=V - 4.2))[0] == 0.0
  assert KEEP_HEADWAY_S > 0


def test_a_lead_a_lane_to_the_side_is_the_one_being_left():
  # close and braking would hold it back -- unless it is already more than LEFT_Y over
  assert run(3.0, ld=lead(d=20.0, a=-1.0, y=-(LEFT_Y + 0.5)))[0] > 0.3
  assert run(3.0, ld=lead(d=20.0, a=-1.0, y=LEFT_Y - 0.5))[0] == 0.0


def test_off_with_a_slower_car_in_the_target_lane():
  assert run(3.0, side=lead(d=TARGET_LANE_SLOWER_M - 10, v=V - 3.0))[0] == 0.0
  # a faster one there is fine
  assert run(3.0, side=lead(d=50.0, v=V + 2.0))[0] > 0.0


def test_no_lead_at_all_is_fine():
  assert run(3.0, ld=lead(present=False))[0] > 0.0


def test_not_into_the_back_of_a_close_car_in_the_target_lane_even_a_faster_one():
  # 0261 seg 15: leadLeft 10 m ahead, 5 km/h faster; the boost ran to +0.6, then -0.6 for 3 s
  assert run(3.0, side=lead(d=10.0, v=V + 1.4))[0] == 0.0
  # well clear and pulling away is still fine
  assert run(3.0, side=lead(d=60.0, v=V + 1.4))[0] > 0.3
