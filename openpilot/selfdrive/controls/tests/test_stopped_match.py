"""match_vision_to_track pass B: a stopped car that vision reads as moving.

The match score multiplies in how well the two speeds agree, so the worse vision misreads a
stopped car's speed the lower that car's score; past 1e-4 the matcher returned before pass B,
the one pass written for this case, ever ran (006a seg 14: vision 45-58 km/h, radar 0 km/h,
same place within 2 m). STOPPED_MATCH_BY_POSITION lets pass B pick by position alone.
"""
from types import SimpleNamespace

import openpilot.selfdrive.controls.radard as rd

R2C = rd.RADAR_TO_CAMERA


class _Track:
  def __init__(self, d, y, v_lead, measured=True):
    self.dRel, self.yRel, self.vLead, self.measured = d, y, v_lead, measured
    self.dPath, self.in_lane_prob, self.cnt = y, 0.8, 50
    self.selected_count = self.is_stopped_car_count = 0
    self.score = 0.0

  def vlead_for_matching(self):
    return self.vLead


def _lead(d, y, v, prob=0.7):
  return SimpleNamespace(x=[d + R2C], y=[-y], v=[v], prob=prob, xStd=[3.0], yStd=[0.5], vStd=[1.0])


def _frames(tracks, lead, n=30):
  picked = None
  for _ in range(n):
    picked = rd.match_vision_to_track(20.0, lead, tracks)
    if picked is not None:
      return picked
  return picked


def _with_flag(value, fn):
  old = rd.STOPPED_MATCH_BY_POSITION
  rd.STOPPED_MATCH_BY_POSITION = value
  try:
    return fn()
  finally:
    rd.STOPPED_MATCH_BY_POSITION = old


class TestStoppedMatch:
  def test_misread_stopped_car_is_matched_after_evidence(self):
    stopped = _Track(52.5, 0.3, 0.0)
    picked = _with_flag(True, lambda: _frames({1: stopped}, _lead(52.0, 0.0, 14.0)))
    assert picked is stopped

  def test_not_on_the_first_frame(self):
    # clutter that lines up for one frame must not brake the car
    stopped = _Track(52.5, 0.3, 0.0)
    picked = _with_flag(True, lambda: rd.match_vision_to_track(20.0, _lead(52.0, 0.0, 14.0), {1: stopped}))
    assert picked is None

  def test_old_behaviour_never_matched_it(self):
    stopped = _Track(52.5, 0.3, 0.0)
    assert _with_flag(False, lambda: _frames({1: stopped}, _lead(52.0, 0.0, 14.0))) is None

  def test_stationary_return_beside_the_lead_is_not_taken(self):
    roadside = _Track(52.5, 6.0, 0.0)
    assert _with_flag(True, lambda: _frames({1: roadside}, _lead(52.0, 0.0, 14.0))) is None

  def test_stationary_return_at_another_distance_is_not_taken(self):
    far = _Track(80.0, 0.3, 0.0)
    assert _with_flag(True, lambda: _frames({1: far}, _lead(52.0, 0.0, 14.0))) is None

  def test_moving_car_vision_agrees_with_still_wins(self):
    car = _Track(50.0, 0.2, 14.0)
    sign = _Track(52.0, 0.5, 0.0)
    picked = _with_flag(True, lambda: _frames({1: car, 2: sign}, _lead(50.0, 0.0, 14.0)))
    assert picked is car
