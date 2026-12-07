"""Bends, driven again in closed loop by the real driving model (tools/tesla_analysis/latsim.py).

Why: the curve hold (LaneCenteringCurveHold) shipped on 11/11 with a unit test that passed against a
stand-in car -- a spring I had assumed. On the road it took the car off the inside of bends as meant
and made them unsteady: lateral accel swing +20 %, lateral jerk +18 % (routes 0267-0270). Nothing
that does not run the model can see that, because the swing is the model answering the trim.

Here recorded bends (tools/tesla_analysis/lateral_windows.txt, 27 in three groups: nine motorway bends
from 11/13 morning, five more from the same day, and 13 from the curvy roads of 11/28-29 at 2.0-3.4
m/s^2, where the aim was found kicking the wheel at sharp exits) are replayed with the car free to
leave the logged path. What the replay is trusted for is tested first, against the road:
  every drive, replayed as it was driven, stays within 0.25 m of the logged path and 0.08 m of where it sat in the lane
  without the hold the first nine sit 0.19 m inside the bend (road, 0240-0263: 0.22)
  with it, 0.04 m (road: 0.08), lateral accel swing +29 %, jerk +17 % (road: +20 %, +18 %)
Then the gate: what ships must not swing or jerk more in these bends than the plain lane centring
did when this was written (data/lateral_replay_baseline.json), and the curve hold must fail it.
What ships now is lane_aim.py (LaneCenteringAim), which moves what the model is shown instead of
adding to what it asks for: it has to pass the same gate and bring the car nearer the middle.

The fourth group is where the lane matters least and the steering most: one exit ramp off the
commute (~65 km/h, 3.3-4.1 m/s^2, next to the 4.0 lateral cap; four passes), a second ramp with
hardly any paint (53-63 km/h, 2.5-3.3 m/s^2; two) and the one low-speed intersection turn the car
took hands-off (30 km/h, 2.2 m/s^2) -- all passed hands-off on the stock model. On 12/07 upstream's Crumbly Cheddar built its steering
there too slowly (0.5 -> 2.0 m/s^2 in 2.05 s against 0.9-1.45 s) and the driver took over -- no
bend in the first three groups is that tight that slow, so nothing here caught it. Replayed, the
stock model stays within 0.21 m of the logged passes; Crumbly leaves the exit by 3.6-4.98 m, the
second ramp by 1.0-1.2 m and the turn by 0.65 m, and Smoked Cheddar and Cheddar fail the exit too.
Running this file with LATSIM_MODEL=<id> checks another model against the same ramp.

The replay needs what the repo does not carry -- the model compiled for this CPU, a clang for
tinygrad, and the segments' video (see latsim.py) -- and is skipped without them. Each run is about
450 model frames (2-3 minutes of a core); latsim.bench caches every run on its own, keyed on the
lateral sources, so only what changed is replayed. `latsim.py bench [AIM_X=...]` prints the table.
"""
import json
import os
import re

import numpy as np
import pytest

from openpilot.tools.tesla_analysis import latsim

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
BASELINE = os.path.join(HERE, 'data', 'lateral_replay_baseline.json')

MAX_OFF_PATH = 0.25      # m, the drive replayed against its own log
MAX_INSIDE_ERROR = 0.08  # m, where the replay puts the car in the lane against where it was
LIMITS = {'swing': 1.10, 'jerk': 1.08}   # shipped / baseline, mean over the bends


FIRST = 'motorway bends (11/13)'    # the nine the curve hold was measured against on the road
EXIT = 'tight ramps and turns (12/07)'  # passed by the stock model hands-off; held to the logged path
MAX_EXIT_OFF_PATH = 0.35                # m; stock 0.02-0.21, Crumbly Cheddar 0.65-4.98


def windows(group=None, exclude=None):
  return [(seg, a, b) for seg, a, b, g in latsim.windows() if (group is None or g == group) and g != exclude]


def shipped() -> tuple[bool, bool]:
  """(curve hold, aim) as the defaults have them."""
  keys = open(os.path.join(ROOT, 'common', 'params_keys.h')).read()
  on = lambda name: re.search(r'"%s",\s*\{[^}]*"(\d)"\}' % name, keys).group(1) == '1'
  return on('LaneCenteringCurveHold'), on('LaneCenteringAim')


OFF, HOLD, AIM = (False, False), (True, False), (False, True)


@pytest.fixture(scope='module')
def replays():
  """{(segment, (hold, aim)): metrics}, and {segment: (hold, aim) the drive had}. The curve hold is
  replayed only on the first nine bends, the ones its road result was measured on."""
  wins = latsim.windows()
  if not all(latsim.available(seg) for seg, *_ in wins):
    pytest.skip('lateral replay needs the compiled model, clang and the segments\' video (see latsim.py)')
  runs, driven = latsim.bench(sorted({OFF, AIM, shipped()}), wins=wins)
  hold, _ = latsim.bench([HOLD], wins=[w for w in wins if w[3] == FIRST])
  return {**runs, **hold}, driven


def mean(runs, cfg, key, group=None):
  return float(np.mean([runs[(seg, cfg)][key] for seg, _, _ in windows(group)]))


class TestTheReplayIsTheRoad:
  def test_the_drive_replayed_stays_on_its_own_path(self, replays):
    runs, driven = replays
    for seg, _, _ in windows():
      m = runs[(seg, driven[seg])]
      assert m['off_path'] < MAX_OFF_PATH, f'{seg}: {m["off_path"]:.2f} m from the logged path'
      assert abs(m['inside'] - m['inside_log']) < MAX_INSIDE_ERROR, f'{seg}: lane position {m["inside"]:+.2f} vs {m["inside_log"]:+.2f} m'

  def test_both_kinds_of_drive_are_in_the_set(self, replays):
    _, driven = replays
    first = [driven[seg][0] for seg, _, _ in windows(FIRST)]
    assert 3 <= sum(first) <= len(first) - 3
    assert sum(d[1] for d in driven.values()) >= 10          # and drives with the aim on

  def test_without_the_hold_the_car_sits_inside_as_measured(self, replays):
    runs, _ = replays
    assert mean(runs, OFF, 'inside', FIRST) == pytest.approx(0.22, abs=0.06)      # road, 0240-0263

  def test_the_hold_does_what_it_did_on_the_road(self, replays):
    runs, _ = replays
    m = lambda cfg, k: mean(runs, cfg, k, FIRST)
    assert m(HOLD, 'inside') < m(OFF, 'inside') - 0.10   # road: 0.22 -> 0.08
    assert m(HOLD, 'swing') / m(OFF, 'swing') == pytest.approx(1.20, abs=0.12)
    assert m(HOLD, 'jerk') / m(OFF, 'jerk') == pytest.approx(1.18, abs=0.10)


class TestBendsStaySteady:
  def ratios(self, runs, cfg, group=None):
    base = json.load(open(BASELINE))
    return {k: mean(runs, cfg, k, group) / float(np.mean([base[seg][k] for seg, _, _ in windows(group)])) for k in LIMITS}

  def test_what_ships_is_no_busier_than_plain_lane_centring(self, replays):
    runs, _ = replays
    got = self.ratios(runs, shipped())
    worse = {k: round(v, 3) for k, v in got.items() if v > LIMITS[k]}
    assert not worse, f'bends are less steady than the baseline: {worse} (limits {LIMITS})'

  def test_the_curve_hold_as_shipped_on_1111_fails(self, replays):
    runs, _ = replays
    got = self.ratios(runs, HOLD, FIRST)
    assert got['swing'] > LIMITS['swing'] and got['jerk'] > LIMITS['jerk'], got

  def test_the_baseline_is_the_plain_lane_centring(self, replays):
    # if this moves, the lane centring itself changed: look at why before refreshing the file
    runs, _ = replays
    got = self.ratios(runs, OFF)
    assert got['swing'] == pytest.approx(1.0, abs=0.10) and got['jerk'] == pytest.approx(1.0, abs=0.08), got


class TestAimKeepsTheCarNearTheMiddle:
  def test_it_is_what_ships(self):
    assert shipped() == AIM

  # The exit ramp is tighter than anything the aim was tuned on; there it only has to hold the ramp
  # (TestTheExitRampIsHeld), not centre the car.
  def test_nearer_the_middle_in_every_bend_that_leaned(self, replays):
    runs, _ = replays
    for seg, _, _ in windows(exclude=EXIT):
      off, aim = runs[(seg, OFF)]['inside'], runs[(seg, AIM)]['inside']
      # the sharpest curvy-road bends (02e0 64/66, 02e4 81, 0.27-0.44 m without it) lean more than AIM_MAX
      # takes back; there it has to have taken back a good part
      assert aim < max(0.16, off - 0.08), f'{seg}: {off:+.2f} -> {aim:+.2f} m inside'
      if off > 0.15:
        assert aim < off - 0.05, f'{seg}: {off:+.2f} -> {aim:+.2f} m'
      assert aim > -0.08, f'{seg}: pushed {-aim:.2f} m to the outside'
    assert float(np.mean([runs[(seg, AIM)]['inside'] for seg, _, _ in windows(exclude=EXIT)])) < 0.12

  def test_as_steady_as_without_it(self, replays):
    runs, _ = replays
    assert mean(runs, AIM, 'swing') / mean(runs, OFF, 'swing') < 1.05
    assert mean(runs, AIM, 'jerk') / mean(runs, OFF, 'jerk') < 1.04
    for seg, _, _ in windows():
      assert runs[(seg, AIM)]['jerk'] / runs[(seg, OFF)]['jerk'] < 1.10, seg


class TestTheExitRampIsHeld:
  def test_it_is_in_the_set(self):
    assert len(windows(EXIT)) == 7

  def test_what_ships_follows_the_hands_off_passes(self, replays):
    runs, _ = replays
    for seg, _, _ in windows(EXIT):
      off = runs[(seg, shipped())]['off_path']
      assert off < MAX_EXIT_OFF_PATH, f'{seg}: {off:.2f} m off the hands-off pass ({latsim.MODEL} model)'
