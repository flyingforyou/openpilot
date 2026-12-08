"""The curve cap reads two sources split by distance. These pin the split.

The model owns everything inside MAP_CURVE_NEAR and the map everything past it, out to the same
4s horizon the model is read over -- except the road-ahead cubic (0x2C8), which is read from
MAP_CURVE_NEAR_2C8 because on 12/07 it saw an interchange loop tighten seconds before the model did
(TestInterchangeLoop0308). Whichever is tighter wins, so the map can slow the car and
never speed it up -- that direction is the whole safety argument for letting a map source touch
a speed cap at all, and it is what most of this file checks.
"""
import pytest

from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.map_cruise import (
  CURVE_LOOKAHEAD_T,
  MAP_CURVE_NEAR,
  MAP_CURVE_NEAR_2C8,
  MapCruiseController,
)

MPH = CV.MPH_TO_MS


class Nav:
  """Only the fields _map_curvature reads."""
  def __init__(self, c2=0.0, c3=0.0, rng=252.0, health=3, csa_c2=0.0, csa_c3=0.0, csa_rng=0.0):
    self.curvC2 = c2
    self.curvC3 = c3
    self.curvRange = rng
    self.curvHealth = health
    self.csaCurvC2 = csa_c2
    self.csaCurvC3 = csa_c3
    self.csaCurvRange = csa_rng


def controller(use_map_curve=True, lat_accel=3.0):
  c = MapCruiseController()
  c.set_config(enabled=True, offset_ratio=1.0, v_max=90 * MPH, use_curve=True,
               curve_lat_accel=lat_accel, use_map_curve=use_map_curve)
  return c


def const_curvature(k):
  """A cubic with no c3 term is a constant curvature of 2*c2 everywhere."""
  return Nav(c2=k / 2.0)


# 60 mph, so the 4s horizon lands at 107m -- past MAP_CURVE_NEAR, which is the case that matters
FAST = 60 * MPH
TOWN = 25 * MPH


class TestWindow:
  def test_reads_a_constant_bend(self):
    assert controller()._map_curvature(const_curvature(0.004), FAST) == pytest.approx(0.004)

  def test_town_speed_asks_nothing_of_the_csa_cubic(self):
    """At 25mph the 4s horizon is 45m: inside MAP_CURVE_NEAR, so the long-reach CSA cubic is silent."""
    assert TOWN * CURVE_LOOKAHEAD_T < MAP_CURVE_NEAR
    assert controller()._map_curvature(Nav(csa_c2=0.01, csa_rng=252.0), TOWN) == 0.0

  def test_town_speed_reads_the_road_ahead_cubic_past_its_near_edge(self):
    assert TOWN * CURVE_LOOKAHEAD_T > MAP_CURVE_NEAR_2C8
    assert controller()._map_curvature(const_curvature(0.02), TOWN) == pytest.approx(0.02)

  def test_crawling_asks_nothing_of_the_map(self):
    """Under ~11mph the 4s horizon is inside MAP_CURVE_NEAR_2C8 too; the bend at the bumper is the model's."""
    crawl = 0.9 * MAP_CURVE_NEAR_2C8 / CURVE_LOOKAHEAD_T
    assert controller()._map_curvature(const_curvature(0.02), crawl) == 0.0

  def test_horizon_moves_with_speed(self):
    """A bend that tightens with distance is seen further into by a faster car."""
    nav = Nav(c2=0.0, c3=1e-6)     # curvature 6e-6 * x, zero at the bumper
    slow = controller()._map_curvature(nav, 40 * MPH)
    fast = controller()._map_curvature(nav, 80 * MPH)
    assert 0.0 < slow < fast

  def test_never_reads_past_the_declared_range(self):
    """Past curvRange the cubic is extrapolation, and a c3 term extrapolates hard."""
    nav = Nav(c2=0.0, c3=1e-6, rng=80.0)
    capped = controller()._map_curvature(nav, FAST)
    assert capped == pytest.approx(6e-6 * 80.0)
    assert capped < controller()._map_curvature(Nav(c2=0.0, c3=1e-6, rng=252.0), FAST)

  def test_extreme_is_found_at_either_end(self):
    """Curvature is linear in x, so a cubic that straightens with distance peaks at the near
    edge and one that tightens peaks at the far edge. Both have to be caught."""
    straightening = Nav(c2=0.005, c3=-1e-7)   # 0.010 at the bumper, easing off with distance
    near = abs(2 * 0.005 + 6 * -1e-7 * MAP_CURVE_NEAR_2C8)
    far = abs(2 * 0.005 + 6 * -1e-7 * (FAST * CURVE_LOOKAHEAD_T))
    assert near > far      # this cubic really does peak at the near edge of the window
    assert controller()._map_curvature(straightening, FAST) == pytest.approx(near)

    tightening = Nav(c2=0.001, c3=1e-7)
    far_t = abs(2 * 0.001 + 6 * 1e-7 * (FAST * CURVE_LOOKAHEAD_T))
    assert controller()._map_curvature(tightening, FAST) == pytest.approx(far_t)

  def test_sign_does_not_matter(self):
    """A left bend and a right bend of the same radius cap the same."""
    left = controller()._map_curvature(const_curvature(0.004), FAST)
    right = controller()._map_curvature(const_curvature(-0.004), FAST)
    assert left == pytest.approx(right) == pytest.approx(0.004)


class TestRefusals:
  @pytest.mark.parametrize("nav", [
    Nav(c2=0.01, health=0),      # gateway says do not use it
    Nav(c2=0.01, rng=0.0),       # nothing described ahead
  ])
  def test_unusable_message_yields_nothing(self, nav):
    assert controller()._map_curvature(nav, FAST) == 0.0

  def test_option_off_yields_nothing(self):
    assert controller(use_map_curve=False)._map_curvature(const_curvature(0.02), FAST) == 0.0

  def test_a_flat_cubic_is_not_a_bend(self):
    assert controller()._map_curvature(Nav(), FAST) == 0.0


class TestOnlySlowsDown:
  """The map is combined with max(), so every one of these is really the same property."""

  def test_map_lowers_the_cap_the_model_would_have_set(self):
    c = controller()
    nav = const_curvature(0.004)
    model_only = c._curve_speed(0.0005)
    combined = c._curve_speed(max(0.0005, c._map_curvature(nav, FAST)))
    assert combined < model_only

  def test_map_cannot_raise_a_cap_the_model_set(self):
    """The model sees a hairpin the map has flattened into a gentle bend. The hairpin wins."""
    c = controller()
    model_k = 0.03
    combined = max(model_k, c._map_curvature(const_curvature(0.001), FAST))
    assert combined == model_k

  def test_a_silent_map_leaves_the_model_alone(self):
    c = controller()
    model_k = 0.008
    assert max(model_k, c._map_curvature(Nav(health=0), FAST)) == model_k

  def test_turning_the_option_off_can_only_raise_the_cap(self):
    """Which is to say: on is the conservative setting, and that is why it is the default."""
    nav = const_curvature(0.004)
    on = controller(use_map_curve=True)._map_curvature(nav, FAST)
    off = controller(use_map_curve=False)._map_curvature(nav, FAST)
    assert on >= off


class TestSpeedItAllows:
  """Sanity on the numbers themselves, at the 3.0 m/s^2 default."""

  @pytest.mark.parametrize("radius_m, expect_mph", [
    (1000, 122),    # motorway sweeper: no constraint
    (250, 61),      # fast A-road bend
    (100, 39),
    (31, 21),       # the measured hairpin, driven through at 17.3mph
  ])
  def test_radius_to_speed(self, radius_m, expect_mph):
    c = controller()
    k = c._map_curvature(const_curvature(1.0 / radius_m), FAST)
    assert c._curve_speed(k) * CV.MS_TO_MPH == pytest.approx(expect_mph, abs=1)

  def test_a_straight_road_is_not_capped_into_traffic(self):
    """1.1% of straights get called a bend by this source; none of them may cap below 45mph.
    The measured worst case over a whole route was 58mph at the 1st percentile."""
    c = controller()
    # the tightest curvature that survived on a genuinely straight road in that measurement
    k = c._map_curvature(const_curvature(0.0007), FAST)
    assert c._curve_speed(k) * CV.MS_TO_MPH > 45


class FullNav(Nav):
  """Everything update() reads, set to a plain 55mph freeway with no bend."""
  def __init__(self, **curv):
    super().__init__(**curv)
    self.valid = True
    self.baseSpeedLimit = self.mapSpeedLimit = 55 * MPH
    self.mppSpeedLimit = self.fusedSpeedLimit = 55 * MPH
    self.speedOffset = 0.0
    self.roadClass = 1
    self.rampType = 0
    self.splineConfidence = 99.0
    self.gpsRoadMatch = 1
    self.fleetSplineSpeed = self.fleetTopQuartileSpeed = self.fleetMedianSpeed = 0.0
    self.nextBranchDist = 300.0
    self.nextBranchRightOffRamp = False


class CS:
  def __init__(self, nav):
    self.navMap = nav
    # the real carState always carries the pedals; the override reads both
    self.gasPressed = False
    self.brakePressed = False
    self.leftBlinker = False
    self.rightBlinker = False


def settle(c, nav, v_ego=FAST, model_k=0.0, n=200):
  """Run past the raise dwell so the target is the road's answer, not the ramp toward it."""
  for _ in range(n):
    c.update(CS(nav), v_ego, 70 * MPH, model_k)
  return c.v_target * CV.MS_TO_MPH


class TestWiredIn:
  """The helper is only useful if update() actually consults it."""

  def test_a_bend_only_the_map_sees_slows_the_car(self):
    straight = settle(controller(), FullNav())
    bend = settle(controller(), FullNav(c2=0.002))    # curvature 0.004, R=250m
    assert straight > 60          # 55 limit plus the over-40 offset, uncapped
    assert bend == pytest.approx(61, abs=2)
    assert bend < straight

  def test_the_option_off_restores_the_old_behaviour(self):
    nav = FullNav(c2=0.002)
    assert settle(controller(use_map_curve=False), nav) == settle(controller(), FullNav())

  def test_the_model_still_wins_where_it_is_tighter(self):
    """Map says gentle, model says hairpin -- the cap is the hairpin's, and it is not credited
    to the map."""
    c = controller()
    assert settle(c, FullNav(c2=0.0005), model_k=0.03) == pytest.approx(21, abs=2)
    assert not c.curve_from_map

  def test_the_map_is_credited_when_it_is_the_tighter_one(self):
    c = controller()
    settle(c, FullNav(c2=0.002), model_k=0.0001)
    assert c.curve_from_map

  def test_nothing_is_credited_on_a_straight(self):
    """curve_from_map is a readout, so it must not light up when no cap is being applied."""
    c = controller()
    settle(c, FullNav())
    assert not c.curve_from_map


class TestCurveRelease:
  """The raise dwell is for the road's limit; the curve cap lifting is taken at once."""

  def _drive(self, c, nav, ks, v=12.0):
    out = []
    for k in ks:
      out.append(c.update(CS(nav), v, 70 * MPH, k) * CV.MS_TO_MPH)
    return out

  def test_leaving_a_bend_restores_the_setpoint_without_the_dwell(self):
    c = controller()
    nav = FullNav()
    settle(c, nav, v_ego=12.0)                      # 55 mph road, setpoint believed
    self._drive(c, nav, [0.03] * 40, v=9.0)         # a tight bend (R=33 m): capped to the curve speed
    assert c.v_output * CV.MS_TO_MPH < 30
    after = self._drive(c, nav, [0.0] * 3)          # the bend is gone from the model's window
    assert after[-1] > 55                           # back to the road's setpoint within 3 frames

  def test_a_rising_limit_still_waits_for_the_dwell(self):
    c = controller()
    nav = FullNav()
    nav.baseSpeedLimit = nav.mapSpeedLimit = nav.mppSpeedLimit = nav.fusedSpeedLimit = 30 * MPH
    settle(c, nav, v_ego=12.0)
    low = c.v_output * CV.MS_TO_MPH
    nav.baseSpeedLimit = nav.mapSpeedLimit = nav.mppSpeedLimit = nav.fusedSpeedLimit = 55 * MPH
    early = self._drive(c, nav, [0.0] * 20)         # 1 s: not believed yet
    assert early[-1] == pytest.approx(low)
    late = self._drive(c, nav, [0.0] * 50)          # past RAISE_DWELL
    assert late[-1] > low + 10

  def test_a_limit_rising_right_after_a_bend_waits_less(self):
    """Turning onto a faster road: within CURVE_RECENT_S of the curve cap the dwell is shorter."""
    from openpilot.selfdrive.controls.lib import map_cruise as mc
    c = controller()
    nav = FullNav()
    nav.baseSpeedLimit = nav.mapSpeedLimit = nav.mppSpeedLimit = nav.fusedSpeedLimit = 30 * MPH
    settle(c, nav, v_ego=9.0)
    self._drive(c, nav, [0.03] * 30, v=9.0)          # the corner
    low = c.v_output * CV.MS_TO_MPH
    nav.baseSpeedLimit = nav.mapSpeedLimit = nav.mppSpeedLimit = nav.fusedSpeedLimit = 45 * MPH
    out = self._drive(c, nav, [0.0] * int((mc.RAISE_DWELL_AFTER_CURVE + 0.2) / 0.05))
    assert out[-1] > low + 10                         # taken after the short dwell, not RAISE_DWELL


class TestCsaSource:
  """0x2E8, the curve-speed-assist cubic, read the same way alongside 0x2C8."""
  def test_csa_alone_is_read(self):
    nav = Nav(health=0, csa_c2=0.002, csa_rng=200.0)
    assert controller()._map_curvature(nav, FAST) == pytest.approx(0.004)

  def test_tighter_of_the_two_wins(self):
    nav = Nav(c2=0.001, csa_c2=0.003, csa_rng=200.0)
    assert controller()._map_curvature(nav, FAST) == pytest.approx(0.006)
    nav = Nav(c2=0.004, csa_c2=0.001, csa_rng=200.0)
    assert controller()._map_curvature(nav, FAST) == pytest.approx(0.008)

  def test_csa_sign_does_not_matter(self):
    # 0x2E8 runs the opposite sign convention to the steering; only the magnitude caps speed
    nav = Nav(health=0, csa_c2=-0.002, csa_rng=200.0)
    assert controller()._map_curvature(nav, FAST) == pytest.approx(0.004)

  def test_csa_says_nothing_inside_the_models_range(self):
    nav = Nav(health=0, csa_c2=0.01, csa_rng=50.0)
    assert controller()._map_curvature(nav, FAST) == 0.0

  def test_turning_the_map_curve_off_drops_csa_too(self):
    nav = Nav(health=0, csa_c2=0.002, csa_rng=200.0)
    assert controller(use_map_curve=False)._map_curvature(nav, FAST) == 0.0


# 12/07 (0308 seg 7): an interchange loop (rampType 4) entered at 72 km/h. Every 0.5 s from 8.8 s before
# the EPAS dropped out (HIGH_ANGLE_REQ at 63 km/h, -49.7 deg, 4.5 m/s^2) to just before it:
# (t from the dropout, vEgo, model curvature as the planner reads it, curvC2, curvC3, curvRange,
#  curvHealth, csaCurvC2, csaCurvC3, csaCurvRange), straight off carState.navMap.
LOOP_0308 = [
  (-8.8, 22.12, 0.0021, -1.8975e-03, 2.2050e-05, 52, 3, -2.9250e-03, 0.0, 174),
  (-8.3, 22.44, 0.0006, -9.0000e-04, 1.6200e-05, 52, 3, -3.2140e-03, 0.0, 152),
  (-7.8, 22.69, 0.0006, 6.7500e-05, 6.1800e-06, 52, 3, -3.5320e-03, 0.0, 142),
  (-7.3, 22.89, 0.0003, 6.6000e-04, -2.5800e-06, 52, 3, -3.8730e-03, 0.0, 122),
  (-6.8, 22.94, 0.0002, 7.5750e-04, -7.4400e-06, 52, 3, -4.2010e-03, 0.0, 112),
  (-6.3, 22.74, 0.0019, 7.5000e-04, -1.2150e-05, 52, 3, -4.4930e-03, 0.0, 92),
  (-5.8, 22.41, 0.0042, 4.8000e-04, -1.5360e-05, 52, 3, -4.8410e-03, 0.0, 82),
  (-5.3, 21.92, 0.0051, 7.5000e-06, -1.7700e-05, 52, 3, -5.0450e-03, 0.0, 74),
  (-4.8, 21.36, 0.0072, -2.6250e-04, -2.5830e-05, 52, 3, -5.5480e-03, 0.0, 64),
  (-4.3, 20.80, 0.0082, -5.4000e-04, -3.5280e-05, 48, 3, -5.3210e-03, 0.0, 66),
  (-3.8, 20.15, 0.0117, -1.1700e-03, -4.5870e-05, 48, 3, -4.7450e-03, 0.0, 68),
  (-3.3, 19.64, 0.0126, -2.2800e-03, -5.2380e-05, 48, 3, -3.8310e-03, 0.0, 68),
  (-2.8, 19.08, 0.0110, -3.4875e-03, -5.4990e-05, 48, 3, -3.3460e-03, 0.0, 58),
  (-2.3, 18.58, 0.0101, -4.7325e-03, -4.7730e-05, 48, 3, -2.4900e-03, 0.0, 60),
  (-1.8, 18.24, 0.0096, -5.8650e-03, -4.1040e-05, 32, 3, -1.4210e-03, 0.0, 60),
  (-1.3, 18.10, 0.0109, -6.9000e-03, -1.6680e-05, 32, 3, -8.1300e-04, 0.0, 80),
  (-0.8, 17.98, 0.0126, -7.6875e-03, 2.1000e-05, 48, 3, -4.3800e-04, 0.0, 70),
  (-0.3, 17.76, 0.0145, -6.8775e-03, 3.1590e-05, 48, 3, -8.8000e-05, 0.0, 58),
]
LOOP_LAT_ACCEL = 3.4   # TeslaMapCurveLatAccel on the car that day
KPH = CV.KPH_TO_MS


def loop_caps(near_2c8_enabled=None):
  """None runs what ships."""
  import openpilot.selfdrive.controls.lib.map_cruise as mc
  saved = mc.MAP_CURVE_NEAR_2C8_ENABLED
  if near_2c8_enabled is not None:
    mc.MAP_CURVE_NEAR_2C8_ENABLED = near_2c8_enabled
  try:
    c = controller(lat_accel=LOOP_LAT_ACCEL)
    out = []
    for t, v, model_k, c2, c3, rng, health, csa_c2, csa_c3, csa_rng in LOOP_0308:
      k = max(model_k, c._map_curvature(Nav(c2, c3, rng, health, csa_c2, csa_c3, csa_rng), v))
      out.append((t, v, c._curve_speed(k)))
    return out
  finally:
    mc.MAP_CURVE_NEAR_2C8_ENABLED = saved


class TestInterchangeLoop0308:
  """The ramp where the wheel let go. The steering asked 4.5 m/s^2 at 63 km/h because the cap
  was still 61-66 km/h; the model only saw the loop tighten ~1 s out, and 0x2C8 -- which had seen it
  2-3 s earlier -- was dropped because its range (32-52 m) never reached MAP_CURVE_NEAR."""

  def test_the_model_alone_left_the_speed_the_loop_could_not_take(self):
    caps = [cap for t, _, cap in loop_caps(near_2c8_enabled=False) if -3.5 <= t <= -1.5]
    assert min(caps) > 58 * KPH   # 59-68; the loop needs ~52-54

  def test_the_road_ahead_cubic_slows_for_it_in_time(self):
    # The tight part (0.015-0.0165 1/m) at 3.4 m/s^2 is ~52-54 km/h. The cap has to be there with
    # >= 3 s to go: from 72 km/h that is a comfortable -1.5 m/s^2, the closed-loop replay's -1.79 peak.
    caps = loop_caps()
    early = [cap for t, _, cap in caps if t <= -3.0 and cap > 0.0]
    assert min(early) < 55 * KPH

  def test_it_is_not_an_overreaction(self):
    """The cubic overshoots the loop a little (0.023 at 48 m); never ask for less than 40 km/h."""
    assert all(cap == 0.0 or cap > 40 * KPH for _, _, cap in loop_caps())

  def test_nothing_changes_before_the_loop(self):
    before = [(a[2], b[2]) for a, b in zip(loop_caps(False), loop_caps()) if a[0] <= -5.3]
    assert all(abs(x - y) < 1e-6 or min(x, y) > 80 * KPH for x, y in before)
