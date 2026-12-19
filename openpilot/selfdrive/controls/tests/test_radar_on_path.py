"""lib/radar_on_path.py: a moving radar track on the model's path becomes the lead without the model."""
from types import SimpleNamespace

import openpilot.selfdrive.controls.lib.radar_on_path as rop
import openpilot.selfdrive.controls.radard as rd


class _Track:
  def __init__(self, d, off, v_lead, measured=True, cnt=50):
    self.dRel, self.pathOffset, self.vLead, self.measured, self.cnt = d, off, v_lead, measured, cnt
    self.yRel, self.vRel, self.vLeadK, self.aLeadK, self.aLead, self.jLead = -off, v_lead - 20.0, v_lead, 0.0, 0.0, 0.0
    self.identifier, self.score, self.classProb, self.length = 7, 0.0, 0.0, 0.0
    self.aLeadTau = SimpleNamespace(x=1.5)
    self.vehicleClass = rd.car.RadarData.RadarPoint.VehicleClass.unknown

  def get_RadarState(self, model_prob=0.0):
    return {'present': True, 'radar': True, 'dRel': self.dRel, 'modelProb': model_prob}


def _run(tracks, n):
  out = None
  for _ in range(n):
    out = rop.update(20.0, tracks)
  return out


def test_commits_after_evidence():
  t = _Track(60.0, 0.8, 15.0)
  assert _run({1: t}, rop.COMMIT - 1) is None
  assert _run({1: t}, 1) is t


def test_off_path_and_structures_ignored():
  assert _run({1: _Track(50.0, 2.0, 15.0)}, 40) is None   # adjacent lane
  assert _run({1: _Track(50.0, 0.3, 0.5)}, 40) is None    # not moving: a sign, a bridge
  assert _run({1: _Track(50.0, 0.3, 15.0, cnt=5)}, 40) is None  # too new
  assert _run({1: _Track(85.0, 1.1, 15.0)}, 40) is None   # far: the limit narrows


def test_near_car_leaving_is_dropped_at_once():
  t = _Track(25.0, 0.5, 15.0)
  assert _run({1: t}, 20) is t
  for off in (0.8, 1.1, 1.4, 1.6, 1.7):    # drifting outward within the release limit
    for _ in range(2):
      t.pathOffset = off
      got = rop.update(20.0, {1: t})
  assert got is None


def test_far_car_rides_out_a_wobble():
  t = _Track(70.0, 0.3, 15.0)
  assert _run({1: t}, 20) is t
  t.pathOffset = 1.7       # path swings on a bend: within release, still counted
  assert _run({1: t}, 5) is t
  t.pathOffset = 2.0       # beyond release: evidence decays, held for a few frames
  assert rop.update(20.0, {1: t}) is t
  assert _run({1: t}, 10) is None


def test_get_lead_uses_it_only_without_a_radar_lead():
  t = _Track(60.0, 0.4, 15.0)
  lead = SimpleNamespace(prob=0.1, x=[61.5], y=[0.0], v=[15.0], a=[0.0], xStd=[3.0], yStd=[0.5], vStd=[1.0])
  for _ in range(rop.COMMIT + 1):
    off = rd.get_lead(20.0, True, {1: t}, lead, 20.0, low_speed_override=False, on_path_enabled=False)
    on = rd.get_lead(20.0, True, {1: t}, lead, 20.0, low_speed_override=False, on_path_enabled=True)
  assert not off['present']
  assert on['present'] and on['dRel'] == 60.0
