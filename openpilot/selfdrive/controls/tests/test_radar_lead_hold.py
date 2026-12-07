"""RadarLeadHold: bridging a vision dropout without following the wrong car.

The hold used to be scoped to close range, where a still-measured track that vision dropped is
almost certainly the car in front. Widening it to the distances the dropouts actually happen at
(44-97 m median) is only safe with the off-path check, so that is what these pin down.
"""
from types import SimpleNamespace

from openpilot.selfdrive.controls.lib.radar_lead_hold import (
  RADAR_LEAD_HOLD_MAX_DPATH,
  RADAR_LEAD_HOLD_MAX_DPATH_FAR,
  RadarLeadHold,
)


def _track(d_rel=40.0, d_path=0.0, measured=True, selected_count=5):
  return SimpleNamespace(dRel=d_rel, dPath=d_path, measured=measured, selected_count=selected_count)


def _hold(hold_dist=100.0, hold_ms=1000, track_id=1):
  h = RadarLeadHold()
  h.configure(hold_dist, hold_ms)
  h.track_id = track_id
  return h


class TestRadarLeadHold:
  def test_disabled_by_default_distance(self):
    h = RadarLeadHold()          # hold_dist 0 = off
    h.track_id = 1
    assert h.candidate({1: _track()}) is None

  def test_holds_a_still_measured_confirmed_track(self):
    assert _hold().candidate({1: _track()}) is not None

  def test_drops_when_radar_stops_measuring(self):
    assert _hold().candidate({1: _track(measured=False)}) is None

  def test_drops_when_vision_never_confirmed_it(self):
    # selected_count is the continuity flag; 0 means this was never our lead
    assert _hold().candidate({1: _track(selected_count=0)}) is None

  def test_drops_beyond_configured_distance(self):
    assert _hold(hold_dist=60.0).candidate({1: _track(d_rel=80.0)}) is None

  def test_holds_out_to_the_configured_distance(self):
    assert _hold(hold_dist=150.0).candidate({1: _track(d_rel=97.0)}) is not None

  def test_budget_runs_out(self):
    h = _hold()
    h.frames = h.max_frames
    assert h.candidate({1: _track()}) is None


class TestOffPathGate:
  """Without this, widening the range means happily following a car in the next lane."""

  def test_near_track_off_path_is_dropped(self):
    t = _track(d_rel=30.0, d_path=RADAR_LEAD_HOLD_MAX_DPATH + 0.1)
    assert _hold().candidate({1: t}) is None

  def test_near_track_on_path_is_held(self):
    t = _track(d_rel=30.0, d_path=RADAR_LEAD_HOLD_MAX_DPATH - 0.1)
    assert _hold().candidate({1: t}) is not None

  def test_far_track_gets_the_looser_limit(self):
    # same offset that is rejected near is accepted past FAR_DREL, where the path estimate is looser
    d_path = RADAR_LEAD_HOLD_MAX_DPATH + 0.2
    assert _hold().candidate({1: _track(d_rel=30.0, d_path=d_path)}) is None
    assert _hold().candidate({1: _track(d_rel=90.0, d_path=d_path)}) is not None

  def test_far_track_still_has_a_limit(self):
    t = _track(d_rel=90.0, d_path=RADAR_LEAD_HOLD_MAX_DPATH_FAR + 0.1)
    assert _hold().candidate({1: t}) is None

  def test_gate_is_symmetric(self):
    for sign in (1, -1):
      t = _track(d_rel=30.0, d_path=sign * (RADAR_LEAD_HOLD_MAX_DPATH + 0.1))
      assert _hold().candidate({1: t}) is None


# --- LeadSpeedSlope -----------------------------------------------------------------------------
from openpilot.selfdrive.controls.lib.radar_lead_hold import LEAD_SPEED_SLOPE_N, LeadSpeedSlope  # noqa: E402


def _feed(s, a, n, t0=0.0, dt=0.1, v0=10.0, ticks=2):
  out = None
  for i in range(n):
    t = t0 + i * dt
    v = v0 + a * i * dt
    for k in range(ticks):                      # radard sees each radar value at two 20 Hz ticks
      out = s.update(t + k * 0.05, 30.0 - i * 0.1, v - 10.0, v)
  return out


def test_slope_recovers_a_constant_acceleration():
  assert abs(_feed(LeadSpeedSlope(), -2.0, 6) + 2.0) < 1e-6


def test_slope_needs_a_full_window():
  assert _feed(LeadSpeedSlope(), -2.0, LEAD_SPEED_SLOPE_N - 1) is None
  assert _feed(LeadSpeedSlope(), -2.0, LEAD_SPEED_SLOPE_N) is not None


def test_repeated_measurement_is_not_a_new_sample():
  s = LeadSpeedSlope()
  for k in range(10):                           # one radar value seen ten times
    assert s.update(k * 0.05, 30.0, -1.0, 9.0) is None
  assert len(s.t) == 1


def test_a_gap_in_measurements_starts_over():
  s = LeadSpeedSlope()
  _feed(s, 1.0, 6)
  assert _feed(s, 1.0, 2, t0=5.0) is None       # history reset after the dropout


def test_clipped_like_the_radar_value():
  assert _feed(LeadSpeedSlope(), -40.0, 6) == -10.0


def _curve_hold(enabled=True, curvature=1 / 150.0, **kw):
  h = _hold(**kw)
  h.curve_enabled = enabled
  h.set_bend(curvature)
  return h


def _moving(d_rel=40.0, d_path=0.0, v_lead=15.0, **kw):
  t = _track(d_rel=d_rel, d_path=d_path, **kw)
  t.vLead = v_lead
  return t


class TestCurveHold:
  """On a ramp bend the model's path overshoots the road and the car ahead falls off it (00002e6
  seg 16). Curve mode only widens persistence of a car vision already confirmed."""

  def test_off_by_default(self):
    import openpilot.selfdrive.controls.lib.radar_lead_hold as rlh
    assert rlh.CURVE_HOLD_ENABLED is False
    h = _hold(); h.set_bend(1 / 100.0)
    assert not h.curve
    assert h.candidate({1: _moving(d_path=RADAR_LEAD_HOLD_MAX_DPATH + 0.5)}) is None

  def test_wider_gate_on_a_bend(self):
    from openpilot.selfdrive.controls.lib.radar_lead_hold import CURVE_HOLD_MAX_DPATH
    h = _curve_hold()
    assert h.candidate({1: _moving(d_path=RADAR_LEAD_HOLD_MAX_DPATH + 0.5)}) is not None
    assert _curve_hold().candidate({1: _moving(d_path=CURVE_HOLD_MAX_DPATH + 0.1)}) is None

  def test_straight_road_keeps_the_narrow_gate(self):
    h = _curve_hold(curvature=1 / 2000.0)
    assert not h.curve
    assert h.candidate({1: _moving(d_path=RADAR_LEAD_HOLD_MAX_DPATH + 0.5)}) is None

  def test_stationary_objects_get_no_curve_treatment(self):
    # a roadside return that briefly won the vision match on a tight bend (02fd seg 13)
    h = _curve_hold()
    assert h.candidate({1: _moving(d_path=RADAR_LEAD_HOLD_MAX_DPATH + 0.5, v_lead=0.0)}) is None
    h = _curve_hold(); h.frames = h.max_frames
    assert h.candidate({1: _moving(v_lead=0.0)}) is None      # nor the longer budget

  def test_longer_budget_on_a_bend(self):
    h = _curve_hold(); h.frames = h.max_frames
    assert h.candidate({1: _moving()}) is not None
    h = _curve_hold(); h.frames = 10_000
    assert h.candidate({1: _moving()}) is None

  def test_gate_flicker_is_bridged_then_released(self):
    from openpilot.common.realtime import DT_MDL
    from openpilot.selfdrive.controls.lib.radar_lead_hold import CURVE_HOLD_GRACE_S, CURVE_HOLD_MAX_DPATH
    h = _curve_hold()
    off = {1: _moving(d_path=CURVE_HOLD_MAX_DPATH + 0.5)}
    grace = int(CURVE_HOLD_GRACE_S / DT_MDL)
    for _ in range(grace):
      h.set_bend(1 / 150.0)
      assert h.candidate(off) is None
      h.observe({'present': False})
      assert h.track_id == 1               # still remembered through the flicker
    h.set_bend(1 / 150.0); h.candidate(off); h.observe({'present': False})
    assert h.track_id == -1                # and let go once the grace runs out

  def test_never_picks_a_new_lead(self):
    h = _curve_hold(track_id=-1)
    assert h.candidate({1: _moving()}) is None

  def test_latch_outlasts_the_bend_briefly(self):
    from openpilot.common.realtime import DT_MDL
    from openpilot.selfdrive.controls.lib.radar_lead_hold import CURVE_HOLD_LATCH_S
    h = _curve_hold()
    for _ in range(int(CURVE_HOLD_LATCH_S / DT_MDL) - 1):
      h.set_bend(0.0)
    assert h.curve
    h.set_bend(0.0)
    assert not h.curve


class TestPathCurvature:
  def test_straight_is_zero(self):
    from openpilot.selfdrive.controls.lib.radar_lead_hold import path_curvature
    assert path_curvature([0, 20, 40, 60], [0, 0, 0, 0]) == 0.0

  def test_circle(self):
    import math
    from openpilot.selfdrive.controls.lib.radar_lead_hold import path_curvature
    r = 150.0
    xs = [r * math.sin(a) for a in (0.1, 0.2, 0.3, 0.4)]
    ys = [r * (1 - math.cos(a)) for a in (0.1, 0.2, 0.3, 0.4)]
    assert abs(path_curvature(xs, ys) - 1 / r) < 1e-6
