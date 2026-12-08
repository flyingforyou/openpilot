import pytest

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.map_cruise import (
  MapCruiseController,
  OVERRIDE_HOLD,
  OFFSET_ABOVE,
  OFFSET_BELOW,
  OFFSET_SPLIT,
)

MPH = CV.MPH_TO_MS
CAR_OFFSET = 10 * MPH          # UI_userSpeedOffset, +10mph on this car in every logged drive


class FakeNav:
  """Only the fields _posted_limit / _with_offset / _fleet_speed actually read."""
  def __init__(self, limit_mph, road_class=4):
    self.valid = True
    self.baseSpeedLimit = limit_mph * MPH
    self.mapSpeedLimit = limit_mph * MPH
    self.mppSpeedLimit = limit_mph * MPH
    self.fusedSpeedLimit = limit_mph * MPH
    self.speedOffset = CAR_OFFSET
    self.roadClass = road_class
    self.rampType = 0
    self.splineConfidence = 99.0
    self.gpsRoadMatch = 1
    self.fleetSplineSpeed = 0.0
    self.fleetTopQuartileSpeed = 0.0
    self.fleetMedianSpeed = 0.0
    # The road-ahead cubic, off unless a test asks for it: health 0 is what the gateway sends
    # where it has no map, and _map_curvature must return nothing for it.
    self.curvC2 = 0.0
    self.curvC3 = 0.0
    self.curvRange = 0.0
    self.curvHealth = 0
    self.csaCurvC2 = 0.0
    self.csaCurvC3 = 0.0
    self.csaCurvRange = 0.0
    self.nextBranchDist = 300.0              # "300 m or more": not counting down to a branch
    self.nextBranchRightOffRamp = False


class FakeCS:
  def __init__(self, nav, gas=False, brake=False):
    self.navMap = nav
    # the pedals: the real carState always carries them, and the override reads both
    self.gasPressed = gas
    self.brakePressed = brake
    self.leftBlinker = False
    self.rightBlinker = False


def make(v_max_mph=90, use_curve=False):
  c = MapCruiseController()
  c.set_config(enabled=True, offset_ratio=1.0,
               v_max=v_max_mph * MPH, use_curve=use_curve, sync_cluster=True)
  return c


def road_class_for(limit_mph):
  """The class cross-check rejects a posted limit above what the class can carry, so a fixture
  has to pair them the way the map does -- a 65 zone is a freeway, not an arterial."""
  if limit_mph > 50:
    return 1
  if limit_mph > 35:
    return 4
  if limit_mph > 30:
    return 5
  return 6


def settle(c, limit_mph, stalk_mph, v_ego_mph=40, n=40, nav=None):
  """Run enough frames for slews and dwells to finish, return the ceiling in mph."""
  cs = FakeCS(nav if nav is not None else FakeNav(limit_mph, road_class_for(limit_mph)))
  for _ in range(n):
    c.update(cs, v_ego_mph * MPH, stalk_mph * MPH)
  return c.v_ceiling / MPH


class TestPerLimitOffset:
  """City limits (up to 45mph) get 5 over, faster roads 10. See OFFSET_SPLIT."""

  @pytest.mark.parametrize("limit,expected", [(25, 30), (30, 35), (35, 40), (40, 45), (45, 50)])
  def test_city_limits_get_five(self, limit, expected):
    assert settle(make(), limit, 70) == pytest.approx(expected, abs=1.0)

  @pytest.mark.parametrize("limit,expected", [(50, 60), (55, 65), (65, 75)])
  def test_fifty_and_up_get_ten(self, limit, expected):
    assert settle(make(), limit, 85) == pytest.approx(expected, abs=1.0)

  def test_split_is_between_forty_five_and_fifty(self):
    # 2026-11-03: MAX 55 on a 45 arterial was too much
    assert (45 * MPH) * 1.001 < OFFSET_SPLIT < (50 * MPH) * 0.999
    assert settle(make(), 45, 85) == pytest.approx(50, abs=1.0)

  def test_car_offset_no_longer_participates(self):
    # UI_userSpeedOffset used to cap the ladder. It is one number for every road and read +10
    # in 99.9% of logged frames, so it only ever suppressed the ladder where it matters.
    nav = FakeNav(25, road_class_for(25))
    nav.speedOffset = 3 * MPH
    assert settle(make(), 25, 70, nav=nav) == pytest.approx(30, abs=1.0)

  def test_ladder_constants_are_ordered(self):
    assert OFFSET_BELOW < OFFSET_ABOVE

  @pytest.mark.parametrize("offset,limit,expected", [(0, 45, 45), (0, 25, 25), (5, 45, 50), (5, 25, 30),
                                                     (10, 45, 50), (10, 55, 65), (10, 25, 30)])
  def test_page_offset_caps_the_ladder(self, offset, limit, expected):
    # 2026-11-03: a 45 road showed MAX 55 and read as the map being wrong
    c = make()
    c.set_config(enabled=True, offset_ratio=1.0, v_max=90 * MPH, sync_cluster=True, offset_max=offset * MPH)
    assert settle(c, limit, 85) == pytest.approx(expected, abs=1.0)


class TestStalkIsATriggerNotASetpoint:
  """A press hands the road to the map; it must not pin the target to itself."""

  def test_ceiling_rises_with_the_posted_limit(self):
    # The logged failure: driver dials 45 on a 45 zone, road opens to 65, MAX stayed at 45.
    c = make()
    settle(c, 45, 45)
    assert settle(c, 65, 45) > 60.0

  def test_ceiling_falls_with_the_posted_limit(self):
    c = make()
    settle(c, 65, 70)
    assert settle(c, 25, 70) < 35.0

  def test_target_ignores_where_the_stalk_sits(self):
    # Same road, three different stalk positions, one answer: the road's.
    c = make()
    assert settle(c, 45, 40) == pytest.approx(50, abs=1.0)
    assert settle(c, 45, 55) == pytest.approx(50, abs=1.0)
    assert settle(c, 45, 80) == pytest.approx(50, abs=1.0)

  def test_a_press_does_not_survive_into_the_next_zone(self):
    c = make()
    settle(c, 45, 80)                       # driver winds it up on a 45
    assert settle(c, 25, 80) < 35.0         # 25 zone still gets 25+5


class TestCapsStillBind:
  def test_fleet_does_not_cap_an_ordinary_road(self):
    # The fleet caps ramps only. It used to cap every road on the theory that it stood in for the
    # bends point curvature misses; measured over 183k non-ramp frames its correlation with
    # lateral acceleration is +0.043, so it was capping for traffic, not geometry. A slow fleet
    # reading on a straight 45 must now leave the posted target alone.
    nav = FakeNav(45, road_class_for(45))
    nav.fleetSplineSpeed = 30 * MPH
    assert settle(make(use_curve=True), 45, 85, nav=nav) == pytest.approx(50.0, abs=1.0)

  def test_ramp_fleet_speed_still_used(self):
    nav = FakeNav(45, road_class_for(45))
    nav.rampType = 1
    nav.fleetSplineSpeed = 30 * MPH
    assert settle(make(use_curve=True), 45, 55, v_ego_mph=25, nav=nav) < 45.0

  def test_configured_max_still_binds(self):
    assert settle(make(v_max_mph=50), 65, 85) <= 51.0

  def test_class_ceiling_still_rejects_an_impossible_limit(self):
    nav = FakeNav(65, 6)                    # local road, 30mph class ceiling
    assert settle(make(), 65, 85, nav=nav) < 55.0

  def test_cap_uses_the_same_ladder(self):
    # A 25 zone may not be capped at 25+10 while its target is 25+5.
    assert settle(make(), 25, 85) <= (25 * MPH + OFFSET_BELOW) / MPH + 1.0


class TestCurveLatAccelCap:
  """The curvature limit is the only geometry cap; the fleet caps ramps only."""

  def _run(self, c, limit_mph, fleet_mph, radius_m, stalk=70, n=40):
    nav = FakeNav(limit_mph, road_class_for(limit_mph))
    nav.fleetSplineSpeed = fleet_mph * MPH
    cs = FakeCS(nav)
    curv = (1.0 / radius_m) if radius_m > 0 else 0.0
    for _ in range(n):
      c.update(cs, 40 * MPH, stalk * MPH, curv)
    return c.v_ceiling / MPH

  def make_curve(self, lat_accel=3.0):
    c = MapCruiseController()
    c.set_config(enabled=True, offset_ratio=1.0, v_max=90 * MPH,
                 use_curve=True, sync_cluster=True, curve_lat_accel=lat_accel)
    return c

  def test_hairpin_curvature_beats_fleet(self):
    # radius 31m, fleet 28.5mph -- the logged hairpin. sqrt(3.0 * 31) = 9.6m/s = 21.4mph.
    assert self._run(self.make_curve(), 45, 28.5, 31) == pytest.approx(21.4, abs=1.5)

  def test_straight_leaves_the_posted_target_alone(self):
    # No curvature to speak of, so the curvature limit is ~100mph and nothing else caps a
    # non-ramp road: the posted target stands even with the fleet reading well below it.
    assert self._run(self.make_curve(), 45, 47.0, 3000) == pytest.approx(50.0, abs=1.0)

  def test_neither_exceeds_the_map_target(self):
    # Both inputs high -> the posted target still bounds it.
    assert self._run(self.make_curve(), 45, 80.0, 3000) == pytest.approx(50, abs=1.0)

  def test_off_leaves_the_hairpin_uncapped(self):
    # curve_lat_accel = 0 turns the only geometry cap off. Nothing else looks at the corner, so
    # even the logged hairpin comes back at the posted target -- this is what the toggle costs.
    assert self._run(self.make_curve(lat_accel=0.0), 45, 28.5, 31) == pytest.approx(50.0, abs=1.0)

  def test_lower_criterion_slows_more(self):
    tight = self._run(self.make_curve(2.5), 45, 40.0, 100)
    loose = self._run(self.make_curve(3.5), 45, 40.0, 100)
    assert tight < loose

  def test_on_ramp_loop_does_get_the_curvature_cap(self):
    # The tight loop at the start of an on-ramp: 14.2% of logged on-ramp frames, where the
    # fleet reads 38.6mph against a car actually doing 27.8.
    c = self.make_curve()
    nav = FakeNav(45, road_class_for(45))
    nav.rampType = 1
    nav.fleetSplineSpeed = 38.6 * MPH
    cs = FakeCS(nav)
    for _ in range(40):
      c.update(cs, 40 * MPH, 70 * MPH, 1.0 / 31)
    assert c.v_ceiling / MPH < 30.0

  def test_on_ramp_merge_is_not_held_back(self):
    # Straight acceleration lane: no curvature, so the cap lets go and the merge guard rules.
    c = self.make_curve()
    nav = FakeNav(45, road_class_for(45))
    nav.rampType = 1
    nav.fleetSplineSpeed = 38.6 * MPH
    cs = FakeCS(nav)
    for _ in range(40):
      c.update(cs, 55 * MPH, 70 * MPH, 0.0)
    assert c.v_ceiling / MPH >= 55.0

  def test_off_ramp_does_get_the_curvature_cap(self):
    c = self.make_curve()
    nav = FakeNav(45, road_class_for(45))
    nav.rampType = 2
    nav.fleetSplineSpeed = 34.0 * MPH
    cs = FakeCS(nav)
    for _ in range(40):
      c.update(cs, 40 * MPH, 70 * MPH, 1.0 / 31)
    assert c.v_ceiling / MPH < 30.0


class TestSetpointFollowsTheRoad:
  """The setpoint is the answer, not the route to it.

  There used to be a rate limit here, and at 0.5 m/s^2 up it was three to four times tighter
  than the planner's own acceleration limits -- a measured 45 -> 55 change took 11 s to reach
  the setpoint while the cluster had shown the new number within half a second. How fast the car
  closes the gap is the planner's decision now; what survives is the wait before a *higher*
  limit is believed at all.
  """
  DT = 0.05

  @staticmethod
  def _drive(c, limit_mph, frames, v_ego_mph=40, ramp=0):
    nav = FakeNav(limit_mph, road_class_for(limit_mph))
    nav.rampType = ramp
    cs = FakeCS(nav)
    out = []
    for _ in range(frames):
      out.append(c.update(cs, v_ego_mph * MPH, 70 * MPH) / MPH)
    return out

  def test_lower_limit_is_taken_at_once(self):
    c = make()
    self._drive(c, 65, 100)
    first = self._drive(c, 35, 1)[0]
    assert first == pytest.approx(40, abs=1.0), "a lower limit is not a suggestion"

  def test_higher_limit_waits_then_arrives_whole(self):
    c = make()
    self._drive(c, 35, 100)
    during = self._drive(c, 65, int(2.0 / self.DT))
    assert during[-1] == pytest.approx(40, abs=1.0), "the wait has to hold the old number"
    after = self._drive(c, 65, int(1.5 / self.DT))
    assert after[-1] == pytest.approx(75, abs=1.0), "and then hand over all of it, not a ramp"

  def test_no_intermediate_values_on_the_way_up(self):
    """The point of the change: one step, not a staircase."""
    c = make()
    self._drive(c, 35, 100)
    seen = self._drive(c, 65, int(6.0 / self.DT))
    between = [v for v in seen if 41 < v < 74]
    assert not between, f"setpoint passed through {sorted({round(v) for v in between})}"

  def test_merging_skips_the_wait(self):
    c = make()
    self._drive(c, 35, 100)
    first = self._drive(c, 65, 1, ramp=1)[0]
    assert first > 41, "an on-ramp cannot afford to wait to be believed"

  def test_ceiling_is_the_road_not_the_setpoint(self):
    """What a cluster shows tracks the road immediately, even inside the wait."""
    c = make()
    self._drive(c, 35, 100)
    self._drive(c, 65, 1)
    assert c.v_ceiling / MPH == pytest.approx(75, abs=1.0)
    assert c.v_output / MPH == pytest.approx(40, abs=1.0)


class TestBaseLimitOutvoted:
  """base leads the other sources, but a lone low reading is a bad map match, not early news.

  Measured over three drives: base agrees with the posted band 91.6% of the time, and on 0.44%
  of frames it read 15+ mph below every other source while those agreed -- a class-4 road
  posting 65 with base claiming 40 or 20. Believing it put the car at 25 there.
  """

  @staticmethod
  def _nav(base, others, road_class=4, ramp=0):
    nav = FakeNav(others, road_class)
    nav.baseSpeedLimit = base * MPH
    nav.rampType = ramp
    return nav

  def test_lone_low_base_is_outvoted(self):
    c = make(v_max_mph=90)
    got = settle(c, 65, 70, nav=self._nav(20, 65, road_class=1))
    assert got == pytest.approx(75, abs=1.0), "three sources saying 65 should beat one saying 20"

  def test_the_other_observed_case(self):
    c = make(v_max_mph=90)
    got = settle(c, 65, 70, nav=self._nav(40, 65, road_class=1))
    assert got == pytest.approx(75, abs=1.0)

  def test_ordinary_disagreement_still_prefers_base(self):
    """base leading the posted band by a few mph is the normal, useful case."""
    c = make()
    got = settle(c, 45, 70, nav=self._nav(40, 45, road_class=4))
    assert got == pytest.approx(45, abs=1.0), "a 5 mph lead is base doing its job"

  @pytest.mark.parametrize("sign, base, road_class", [(25, 30, 5), (25, 35, 5), (30, 35, 5), (35, 45, 4)])
  def test_base_above_the_others_is_outvoted(self, sign, base, road_class):
    """12/05 (02fa, 02fb): base one step over a 25/30 sign held the target at sign +10 for minutes."""
    c = make()
    got = settle(c, sign, 70, nav=self._nav(base, sign, road_class=road_class))
    assert got == pytest.approx(sign + 5, abs=1.0), f"a {sign} sign is +5, not base {base} +5"

  def test_base_above_still_leads_when_the_others_disagree(self):
    """Only an agreeing pair or more outvotes it: one source moving with base is a rise in progress."""
    c = make()
    nav = self._nav(35, 25, road_class=5)
    nav.mppSpeedLimit = 35 * MPH
    got = settle(c, 25, 70, nav=nav)
    assert got == pytest.approx(40, abs=1.0)

  def test_never_on_a_ramp(self):
    """Off-ramp: base dropping first is the early warning, not a bad match. 539 of the observed
    frames were here, and overriding base would hold the freeway limit down the exit."""
    c = make(v_max_mph=90)
    got = settle(c, 65, 70, nav=self._nav(20, 65, road_class=1, ramp=2))
    assert got == pytest.approx(25, abs=1.0), "base has to keep its say on a ramp"

  def test_dropped_not_replaced(self):
    """The others are not thereby right: a 65 on a class-4 road is still refused, and the car
    falls back to the class ceiling rather than to either bad number."""
    c = make()
    got = settle(c, 65, 70, nav=self._nav(20, 65, road_class=4))
    assert got > 30, f"should not still be crawling at 25, got {got:.0f}"
    assert got <= 61, f"and should not have believed the 65 either, got {got:.0f}"

  def test_needs_two_agreeing_sources(self):
    c = make()
    nav = self._nav(20, 65, road_class=1)
    nav.mppSpeedLimit = 0.0
    nav.fusedSpeedLimit = 0.0
    got = settle(c, 65, 70, nav=nav)
    assert got == pytest.approx(25, abs=1.0), "one dissenter is not a vote"


class TestClassCeilingSizing:
  """The cross-check has to reject a limit from the road behind without rejecting this one.

  Measured over 421k frames: 35 is the most common posted limit on a class-6 road (9725 frames,
  against 8378 for 30). With the ceiling at 30 it was thrown away as stale on every one of them,
  and the unmapped fallback then held whatever the target already was -- a measured minute at
  25 mph on a 35 mph road.
  """

  @pytest.mark.parametrize("limit,expected", [(25, 30), (30, 35), (35, 40)])
  def test_class_six_accepts_its_own_limits(self, limit, expected):
    c = make()
    assert settle(c, limit, 70, nav=FakeNav(limit, 6)) == pytest.approx(expected, abs=1.0)

  @pytest.mark.parametrize("limit", [45, 65])
  def test_class_six_still_refuses_a_faster_road(self, limit):
    """These are the stale-limit case the cross-check exists for. Refusing means the target is
    held under the class cap rather than the limit's own offset -- not that it drops below the
    number itself, which the offset ladder was always going to sit above."""
    c = make()
    got = settle(c, limit, 70, nav=FakeNav(limit, 6))
    believed = limit + (10 if limit >= 40 else 5)
    assert got < believed, f"a {limit} on a residential road was believed, got {got:.0f}"
    assert got <= 41, f"and should be held at the class cap, got {got:.0f}"

  def test_class_four_still_refuses_a_freeway_limit(self):
    """5.97% of frames, and the reason the whole cross-check is here."""
    c = make()
    assert settle(c, 65, 70, nav=FakeNav(65, 4)) < 65


class TestAcceleratorOverride:
  """The driver pressing the accelerator is the one input here that is not a guess about the road.
  Without it the map's number survived the override, so releasing the pedal braked away the speed
  just asked for -- on a road whose limit the map had not caught up with, that reads as the car
  undoing the driver."""

  LIMIT = 35
  FAST = 55

  def _settled(self):
    """A controller sitting on the map's answer for a 35 mph road."""
    c = make()
    nav = FakeNav(self.LIMIT, road_class_for(self.LIMIT))
    cs = FakeCS(nav)
    out = 0.0
    for _ in range(400):
      out = c.update(cs, 20 * MPH, 70 * MPH)
    return c, nav, out / MPH

  def _run(self, c, nav, n, v_ego_mph, gas=False, brake=False):
    cs = FakeCS(nav, gas=gas, brake=brake)
    out = 0.0
    for _ in range(n):
      out = c.update(cs, v_ego_mph * MPH, 70 * MPH)
    return out / MPH

  def test_map_owns_the_setpoint_without_the_pedal(self):
    _, _, out = self._settled()
    assert out == pytest.approx(self.LIMIT, abs=6)

  def test_pedal_raises_the_setpoint_immediately(self):
    c, nav, base = self._settled()
    # one frame: no dwell, because this is the driver and not the map changing its mind
    out = self._run(c, nav, 1, self.FAST, gas=True)
    assert out > base and out == pytest.approx(self.FAST, abs=1)

  def test_setpoint_survives_the_release(self):
    c, nav, _ = self._settled()
    self._run(c, nav, 20, self.FAST, gas=True)
    out = self._run(c, nav, 1, self.FAST)          # pedal up
    assert out == pytest.approx(self.FAST, abs=1), "braked away the speed just asked for"

  def test_override_expires_and_the_map_takes_over(self):
    c, nav, base = self._settled()
    self._run(c, nav, 20, self.FAST, gas=True)
    out = self._run(c, nav, int(OVERRIDE_HOLD / DT_MDL) + 20, self.FAST)
    assert out == pytest.approx(base, abs=1), "a standing override pins MAX to one number"

  def test_brake_ends_it_at_once(self):
    c, nav, base = self._settled()
    self._run(c, nav, 20, self.FAST, gas=True)
    out = self._run(c, nav, 1, self.FAST, brake=True)
    assert out == pytest.approx(base, abs=1)

  def test_configured_ceiling_still_outranks_the_pedal(self):
    c = make(v_max_mph=60)
    nav = FakeNav(self.LIMIT, road_class_for(self.LIMIT))
    self._run(c, nav, 400, 20)
    out = self._run(c, nav, 5, 90, gas=True)
    assert out <= 60 + 1e-6


class TestOnRampOldLimit:
  """On most on-ramps the posted limit is still the road being left (33 of 51 over routes 0201-0263),
  and the posted cap held the car to it: 11/04 and 11/10, posted 35, the car sat at 40 mph down the
  acceleration lane with the fleet at 49-53 mph. The fleet's speed outranks that cap on an on-ramp."""

  @staticmethod
  def _nav(posted_mph=35, fleet_mph=53, ramp=1):
    nav = FakeNav(posted_mph, road_class_for(posted_mph))
    nav.baseSpeedLimit = 0.0                 # base goes to 0 on the ramp; map/mpp/fused keep the old road
    nav.rampType = ramp
    nav.fleetSplineSpeed = fleet_mph * MPH
    return nav

  @staticmethod
  def _out(c, nav, v_ego_mph=40, curvature=0.0, n=60):
    cs = FakeCS(nav)
    for _ in range(n):
      out = c.update(cs, v_ego_mph * MPH, 40 * MPH, curvature)
    return out / MPH

  def test_follows_the_fleet_past_the_old_limit(self):
    assert self._out(make(), self._nav()) == pytest.approx(53.0, abs=0.5)

  def test_switch_off_is_the_old_cap(self, monkeypatch):
    import openpilot.selfdrive.controls.lib.map_cruise as mc
    monkeypatch.setattr(mc, 'RAMP_ON_FLEET_CAP', False)
    assert self._out(make(), self._nav()) == pytest.approx(40.0, abs=0.5)

  def test_no_wait_to_raise(self):
    c = make()
    self._out(c, self._nav(fleet_mph=38), n=60)
    assert self._out(c, self._nav(fleet_mph=53), n=1) == pytest.approx(53.0, abs=0.5)

  def test_off_ramp_keeps_the_cap(self):
    assert self._out(make(), self._nav(ramp=2)) <= 40.5

  def test_ordinary_road_keeps_the_cap(self):
    assert self._out(make(), self._nav(ramp=0)) <= 40.5

  def test_configured_max_still_binds(self):
    assert self._out(make(v_max_mph=45), self._nav()) <= 45.01

  def test_curve_cap_still_binds(self):
    c = MapCruiseController()
    c.set_config(enabled=True, offset_ratio=1.0, v_max=90 * MPH, use_curve=True, sync_cluster=True, curve_lat_accel=3.0)
    assert self._out(c, self._nav(), curvature=1.0 / 31) < 30.0

  def test_fleet_under_the_cap_is_unchanged(self):
    assert self._out(make(), self._nav(posted_mph=65, fleet_mph=70), v_ego_mph=50) == pytest.approx(70.0, abs=0.5)

  def test_ramp_end_hands_back_to_the_posted_limit(self):
    c = make()
    self._out(c, self._nav())
    after = FakeNav(65, 1)
    assert self._out(c, after, v_ego_mph=53, n=100) == pytest.approx(75.0, abs=0.5)

  def test_ramp_end_with_the_old_limit_still_posted_is_capped_again(self):
    # nothing new after the ramp: 10 s after each of the 50 replayed ramps the output is identical
    c = make()
    self._out(c, self._nav())
    assert self._out(c, self._nav(ramp=0), v_ego_mph=53, n=100) <= 40.5


class TestDeadConfidenceField:
  """The 2026-10-17 car firmware stopped filling UI_splineLocConfidence and baseMapSpeedLimit
  (both read 0 forever) while mapSpeedLimit/mpp/fused kept working. A dead 0 must not reject
  every posted limit -- that held a 65 mph freeway at the class-5/6 ceiling, 30-35 mph."""

  @staticmethod
  def _post_update_nav(limit_mph):
    nav = FakeNav(limit_mph, road_class_for(limit_mph))
    nav.splineConfidence = 0
    nav.baseSpeedLimit = 0.0
    return nav

  def test_follows_posted_limit_when_field_is_dead(self):
    c = make()
    shown = settle(c, 65, 30, v_ego_mph=60, n=200, nav=self._post_update_nav(65))
    assert c.source == 'map'
    assert shown >= 65

  def test_low_confidence_still_rejected_once_field_is_alive(self):
    c = make()
    settle(c, 45, 30, n=40)                    # firmware that reports confidence: 99
    nav = FakeNav(45, road_class_for(45))
    nav.splineConfidence = 10                  # a genuine re-localisation
    for _ in range(40):
      c.update(FakeCS(nav), 40 * MPH, 30 * MPH)
    assert c.source != 'map'


class TestExitPreDecel:
  """rampType turns to 2 at the gore and the fleet's speed steps 120 -> 85-99 km/h with it, so the car
  arrived at motorway speed and braked on the ramp. UI_nextBranchDist counts the last 300 m to it;
  with the driver's right blinker before it, the output comes down ahead of the gore."""
  KPH = 1 / 3.6

  @staticmethod
  def _nav(dist=300.0, right_off=True, road_class=1):
    nav = FakeNav(65, road_class)
    nav.nextBranchDist = dist
    nav.nextBranchRightOffRamp = right_off
    return nav

  def _drive(self, c, blinker_s=3.0, gap_s=5.0, v0_kph=120.0, left_after=False, gas=False, nav_kw=None, pass_by=False):
    """Blinker, a pause, then the 300 m countdown at the car's own speed. Returns the outputs (km/h)
    during the countdown and for 3 s after it."""
    v = v0_kph * self.KPH
    cs = FakeCS(self._nav(**(nav_kw or {})))
    cs.navMap.nextBranchDist = 300.0
    for _ in range(100):                      # settle on the road's own target
      c.update(cs, v, 75 * MPH)
    cs.rightBlinker = True
    for _ in range(int(blinker_s / DT_MDL)):
      c.update(cs, v, 75 * MPH)
    cs.rightBlinker = False
    cs.leftBlinker = left_after
    for _ in range(int(gap_s / DT_MDL)):
      c.update(cs, v, 75 * MPH)
    cs.leftBlinker = False
    cs.gasPressed = gas
    d = 299.0
    outs = []
    while d > 0.0:
      cs.navMap.nextBranchDist = 10.0 * int(d / 10.0)
      out = c.update(cs, v, 75 * MPH)
      outs.append(out / self.KPH)
      v = min(v, out) if out < v else v      # the car follows a lower target at once (worst case for the cap)
      d -= v * DT_MDL
    after = []
    cs.navMap.nextBranchDist = 300.0
    if not pass_by:
      cs.navMap.rampType = 2
      cs.navMap.fleetSplineSpeed = 93 * self.KPH
    for _ in range(int(3.0 / DT_MDL)):
      after.append(c.update(cs, v, 75 * MPH) / self.KPH)
    return outs, after

  def test_slows_to_the_gore_speed(self):
    outs, after = self._drive(make())
    assert outs[0] > 119.0                               # 300 m out the profile is still above the car
    assert outs[-1] == pytest.approx(100.0, abs=2.5)      # and at the gore it is the driver's own speed there
    assert after[-1] == pytest.approx(93.0, abs=0.5)      # then the ramp's fleet speed, a small step

  def test_profile_is_gentle(self):
    outs, _ = self._drive(make())
    v = [o * self.KPH for o in outs]
    worst = min((b - a) / DT_MDL for a, b in zip(v, v[1:]))
    # the field moves in 10 m steps, so single frames step; over any second it is the profile's 0.7
    per_s = min((v[i + 20] - v[i]) for i in range(len(v) - 20))
    assert per_s > -1.0 and worst > -8.0

  def test_no_blinker_no_slowing(self):
    outs, _ = self._drive(make(), blinker_s=0.0)
    assert min(outs) > 119.0

  def test_old_blinker_does_not_count(self):
    outs, _ = self._drive(make(), gap_s=40.0)
    assert min(outs) > 119.0

  def test_left_blinker_takes_it_back(self):
    outs, _ = self._drive(make(), left_after=True)
    assert min(outs) > 119.0

  def test_seen_through_once_taken_up(self):
    # 26 s after the blinker when the count starts: still an exit 9 s later, when the blinker is 35 s old
    outs, _ = self._drive(make(), gap_s=26.0)
    assert outs[-1] == pytest.approx(100.0, abs=2.5)

  def test_not_for_a_left_branch_or_another_road(self):
    assert min(self._drive(make(), nav_kw={'right_off': False})[0]) > 119.0
    c = make()
    outs, _ = self._drive(c, v0_kph=70.0, nav_kw={'road_class': 4})
    assert c.exit_cap == 0.0

  def test_passing_the_exit_gives_the_speed_back(self):
    outs, after = self._drive(make(), pass_by=True)
    assert after[-1] > 119.0

  def test_pedal_outranks_it(self):
    outs, _ = self._drive(make(), gas=True)
    assert min(outs) > 119.0

  def test_never_raises(self):
    outs, _ = self._drive(make(), v0_kph=85.0)
    assert max(outs) <= 75 * MPH / self.KPH + 0.01

  def test_switches(self, monkeypatch):
    import openpilot.selfdrive.controls.lib.map_cruise as mc
    c = make()
    c.exit_decel = False
    assert min(self._drive(c)[0]) > 119.0
    monkeypatch.setattr(mc, 'EXIT_PREDECEL', False)
    assert min(self._drive(make())[0]) > 119.0

  def test_cluster_max_is_left_alone(self):
    c = make()
    self._drive(c)
    # v_ceiling is what the cluster's MAX is synced to; the profile must not walk it down
    c2 = make()
    cs = FakeCS(self._nav())
    for _ in range(100):
      c2.update(cs, 33.0, 75 * MPH)
    cs.rightBlinker = True
    cs.navMap.nextBranchDist = 50.0
    for _ in range(40):
      out = c2.update(cs, 33.0, 75 * MPH)
    assert out < c2.v_ceiling - 3.0


class TestHoldTakesTheFleet:
  """Off a ramp onto a class-5 road whose limit read 45 mph for 8 s (over the class's 35, so rejected):
  the target stayed at the ramp's last 28 km/h with the fleet at 65-68 (022e seg 18, 0256 seg 20)."""
  KPH = 1 / 3.6

  def _after_ramp(self, c, fleet_kph=67.0, road_class=5, posted_mph=45, n=200):
    ramp = FakeNav(65, 4)
    ramp.baseSpeedLimit = 0.0
    ramp.rampType = 2
    ramp.fleetSplineSpeed = 28 * self.KPH
    cs = FakeCS(ramp)
    for _ in range(100):
      c.update(cs, 28 * self.KPH, 28 * self.KPH)
    road = FakeNav(posted_mph, road_class)
    road.fleetSplineSpeed = fleet_kph * self.KPH
    cs = FakeCS(road)
    for _ in range(n):
      out = c.update(cs, 28 * self.KPH, 28 * self.KPH)
    return out / self.KPH

  def test_raised_to_the_class_ceiling(self):
    c = make()
    assert self._after_ramp(c) == pytest.approx(40 * MPH / self.KPH, abs=0.5)    # 35 + 5, what an honest 35 gets
    assert c.source in ('stale', 'hold')

  def test_never_past_the_fleet(self):
    assert self._after_ramp(make(), fleet_kph=45.0) == pytest.approx(45.0, abs=0.5)

  def test_waits_out_the_dwell(self):
    assert self._after_ramp(make(), n=10) == pytest.approx(28.0, abs=0.5)

  def test_no_fleet_or_a_slower_fleet_holds_as_before(self):
    assert self._after_ramp(make(), fleet_kph=0.0) == pytest.approx(28.0, abs=0.5)
    assert self._after_ramp(make(), fleet_kph=20.0) == pytest.approx(28.0, abs=0.5)

  def test_switch_off_is_the_old_hold(self, monkeypatch):
    import openpilot.selfdrive.controls.lib.map_cruise as mc
    monkeypatch.setattr(mc, 'HOLD_FLEET_RAISE', False)
    assert self._after_ramp(make()) == pytest.approx(28.0, abs=0.5)

  def test_an_honest_limit_is_untouched(self):
    # 35 on a class-5 road is believed: mapped, not held, and the fleet above it changes nothing
    assert self._after_ramp(make(), posted_mph=35, fleet_kph=80.0) == pytest.approx(40 * MPH / self.KPH, abs=0.5)
