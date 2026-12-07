from __future__ import annotations

import math

from typing import TYPE_CHECKING, Any

from openpilot.common.realtime import DT_MDL

if TYPE_CHECKING:
  from openpilot.selfdrive.controls.radard import Track

# Radar lead hold. get_lead gates on the vision prob before any radar matching, so a dip in model
# confidence throws away a radar track that is still measuring the car in front.
# Measured on this car's logs (365 segments, 148 engaged min): with the lead inside 30m, the
# radar->vision fallback moves the reported distance +4.9m median / +9.8m p90, and 59% of those
# fallbacks over-read by more than 2m (median: a real 18.4m reported as 24.8m). The car then
# believes it has room it does not have. Holding the track we were already following bridges the
# dip instead of accepting that jump.
#
# Originally scoped to close range, where over-reading is the dangerous direction. The 09-01 and
# 09-02 routes showed the same dropout happening far out and far more often: the lead is lost at a
# median 44 m and 97 m respectively, and 90% of radar<->vision flips left the vision model tracking
# the same car while the reported distance jumped 5.7-11.9 m. That is the radar association
# breaking, not the object changing, so it is exactly what this bridges -- the distance ceiling is
# a param (RadarLeadHoldCm), not anything structural.
RADAR_LEAD_HOLD_DEFAULT_MS = 1000

# What makes holding safe at range. Close in, a still-measured track that vision dropped is almost
# certainly the same car. Far out it has room to be a car in the next lane that the path has bent
# away from, so refuse to hold one that has drifted off our path. Limits follow carrot's sticky
# track, which solves the same problem with the same numbers.
RADAR_LEAD_HOLD_MAX_DPATH = 0.8      # m off the predicted path, within FAR_DREL
RADAR_LEAD_HOLD_MAX_DPATH_FAR = 1.2  # m, beyond it -- the path estimate itself is looser out there
RADAR_LEAD_HOLD_FAR_DREL = 60.0      # m

# Curve hold (off unless enabled). On a ramp bend the model's own path can overshoot the road
# (00002e6 seg 16: +5 m at 40 m, +11 m at 60 m, on a single-lane ramp that turned the other way), so
# the car ahead -- inside the lane lines, tracked by the radar -- falls off the model's path and its
# lead prob drops to 0.02-0.15 for seconds. The straight-road gates above then let it go within a
# frame. While we or the model's path are bending, a track vision already confirmed may sit
# further from the lane centre, for longer, and may fail the gate for a few frames without the hold
# ending. Only persistence is widened: nothing here can pick a new lead.
CURVE_HOLD_ENABLED = False
CURVE_HOLD_MIN_CURV = 1.0 / 400.0    # 1/m, ego yaw rate / speed or the model path ahead
CURVE_HOLD_MAX_DPATH = 2.0           # m off the lane centre, within FAR_DREL
CURVE_HOLD_MAX_DPATH_FAR = 2.5       # m, beyond it
CURVE_HOLD_MS = 3000
CURVE_HOLD_GRACE_S = 0.5             # the gate may fail this long before the hold ends
CURVE_HOLD_LATCH_S = 1.0             # curve mode lasts this long after the bend measure drops
# Moving cars only. On a tight bend a stationary roadside return can briefly win the vision match
# (02fd seg 13, R58 m: a 0 km/h track the car drove past at -0.8 m/s^2); holding it longer only
# prolongs the mistake. Stopped cars in our path have their own path (lib/stopped_ahead.py).
CURVE_HOLD_MIN_VLEAD = 3.0           # m/s


def path_curvature(path_x, path_y, x_lo: float = 20.0, x_hi: float = 60.0) -> float:
  """Largest |curvature| of a circle through the origin and the model path between x_lo and x_hi."""
  best = 0.0
  for x, y in zip(path_x, path_y, strict=False):
    if x_lo <= x <= x_hi:
      best = max(best, abs(2.0 * y / (x * x + y * y)))
  return best


class RadarLeadHold:
  """Keep following a radar track through a vision dropout.

  Strictly persistence: the held track is one the vision model already confirmed as the lead, so
  this can never promote radar clutter (overhead signs, guardrails) into a lead on its own. It
  only refuses to *discard* a track, and only while the radar is still measuring it, it has not
  jumped, it is on our path, it is inside the configured distance, and the hold budget
  has not run out.
  """

  def __init__(self):
    self.hold_dist = 0.0      # m; 0 disables the feature
    self.max_frames = 0
    self.track_id = -1
    self.frames = 0
    self.used = False         # set by get_lead when it took the hold path this frame
    self.curve_enabled = CURVE_HOLD_ENABLED
    self.curve = False        # bending this frame (latched), see set_bend
    self.curve_frames_left = 0
    self.misses = 0           # consecutive frames the held track failed the curve gate
    self.alive = False        # the held track still exists, is measured and is the confirmed one
    self.alive_moving = False  # ... and is a moving car while we are on a bend (curve mode applies)

  def configure(self, hold_dist: float, hold_ms: int) -> None:
    self.hold_dist = max(0.0, hold_dist)
    self.max_frames = max(1, int((hold_ms / 1000.0) / DT_MDL))

  def set_bend(self, curvature: float) -> None:
    """|curvature| (1/m) we or the model's path are on this frame."""
    if self.curve_enabled and curvature >= CURVE_HOLD_MIN_CURV:
      self.curve_frames_left = int(CURVE_HOLD_LATCH_S / DT_MDL)
    elif self.curve_frames_left > 0:
      self.curve_frames_left -= 1
    self.curve = self.curve_enabled and self.curve_frames_left > 0

  def candidate(self, tracks: dict[int, Track]) -> Track | None:
    """The track we may keep publishing this frame, or None."""
    self.alive = self.alive_moving = False
    if self.hold_dist <= 0.0 or self.track_id < 0:
      return None
    track = tracks.get(self.track_id)
    # selected_count is the continuity flag: Track.update zeroes it the moment the track stops
    # being measured or jumps, so a nonzero count means this is still the same object vision
    # confirmed, and _update_match_counters zeroes it as soon as vision picks someone else.
    if track is None or not track.measured or track.selected_count <= 0:
      return None
    if not 0.0 < track.dRel < self.hold_dist:
      return None
    curve = self.curve and track.vLead >= CURVE_HOLD_MIN_VLEAD
    max_frames = max(self.max_frames, int((CURVE_HOLD_MS / 1000.0) / DT_MDL)) if curve else self.max_frames
    if self.frames >= max_frames:
      return None
    self.alive = True
    self.alive_moving = curve
    # Drifted out of our path: at range that is the failure mode holding would turn into following
    # the wrong car, and selected_count alone will not catch it -- the track is still measured and
    # still the one vision last confirmed, it has just stopped being in front of us.
    far = track.dRel >= RADAR_LEAD_HOLD_FAR_DREL
    if curve:
      max_dpath = CURVE_HOLD_MAX_DPATH_FAR if far else CURVE_HOLD_MAX_DPATH
    else:
      max_dpath = RADAR_LEAD_HOLD_MAX_DPATH_FAR if far else RADAR_LEAD_HOLD_MAX_DPATH
    if abs(track.dPath) > max_dpath:
      return None
    return track

  def observe(self, lead: dict[str, Any]) -> None:
    """Bookkeeping against the lead that was actually published."""
    if lead.get('present') and lead.get('radar'):
      if self.used and lead.get('radarTrackId', -1) == self.track_id:
        self.frames += 1      # still bridging the same dropout, burn budget
        self.misses = 0
      else:
        # vision agrees again (or picked a different track): restore the full budget
        self.track_id = int(lead.get('radarTrackId', -1))
        self.frames = 0
        self.misses = 0
    elif self.alive_moving and self.track_id >= 0 and self.misses < int(CURVE_HOLD_GRACE_S / DT_MDL):
      # on a bend the gate may flicker; keep the track for a few frames, burning budget
      self.misses += 1
      self.frames += 1
    else:
      self.track_id = -1
      self.frames = 0
      self.misses = 0
    self.used = False


# The lead's acceleration straight from the radar, instead of differentiating its speed.
#
# radard has always estimated aLeadK by running the lead's speed through a two-state Kalman filter
# with low gains (K 0.20 / 0.29), tuned to keep radar speed noise from turning into phantom braking.
# The price is lag. The Bosch unit on this car reports each track's relative acceleration itself
# (LongAccel, 0.03125 m/s^2 steps), and radard never read it.
#
# Measured over 1078 segments against the lead's true acceleration (a centred difference of its
# speed, so no lag of its own), the time to register a change past 0.5 m/s^2:
#
#                       braking onset           accelerating onset      |a|>0.5 while steady
#   aLeadK (Kalman)     +0.74 s, catches 72%    +0.70 s, catches 78%    2.74%
#   a_ego + LongAccel   +0.30 s, catches 87%    +0.29 s, catches 91%    3.31%
#
# Where both saw it, the radar value was first 99% of the time. Low-pass filtering it does not
# lower the false-alarm rate at all (3.2-3.5% for tau 0.05-0.25 s) -- that disagreement is not
# high-frequency noise -- it only adds lag, so the value is used raw. Both directions matter for
# the stop-and-go lurch: on route 00000178 seg 6 the lead had finished accelerating (true +0.15)
# while aLeadK still read +0.75, and the car was still commanding +1.68 because of it.
#
# CarrotPilot has the same branch (a_lead = aRel + a_ego) but hard-disabled with `if True:`; its
# fleet is mostly Hyundai radars, where aRel is not usable. That does not transfer to this radar.
RADAR_LEAD_ACCEL_CLIP = (-10.0, 5.0)


def radar_lead_accel(a_rel: float, a_ego: float) -> float | None:
  """Absolute lead acceleration from the radar's own relative value, or None if it gave none."""
  if a_rel is None or not math.isfinite(a_rel) or not math.isfinite(a_ego):
    return None
  lo, hi = RADAR_LEAD_ACCEL_CLIP
  return min(max(a_rel + a_ego, lo), hi)


# The lead's acceleration as the slope of its own speed (vRel + vEgo, aligned by radarDelay) over the
# last few radar measurements, instead of the radar's LongAccel. 683 segments (10/01-10/08), lag to
# register a change past 0.5 m/s^2 against a zero-lag reference (centred difference of that speed),
# then against an independent one (second difference of range + our own acceleration):
#
#                          braking        accelerating    |a|>0.5 while steady   RMS
#   a_ego + LongAccel      +0.43 s 80%    +0.43 s 74%     5.65%                  0.35
#   speed slope, 4 samples +0.28 s 94%    +0.29 s 94%     2.64%                  0.24
#     range reference:     +0.40 -> +0.36 s braking, +0.51 -> +0.40 s accelerating
#
# LongAccel trails because the radar smooths it internally; the Doppler speed it comes from does not.
# 3 samples is faster still (+0.20 s) but no quieter than LongAccel (5.3 %); 5 samples +0.34 s. The
# radar sends a new value every ~0.1 s and radard sees it at its own 20 Hz tick -- timing samples by
# that tick instead of the true arrival changed nothing measurable (+0.28 s, 2.6 %).
LEAD_SPEED_SLOPE_N = 4
LEAD_SPEED_SLOPE_MAX_GAP = 0.3     # s between measurements before the history starts over
LEAD_SPEED_SLOPE_MAX_SPAN = 0.6    # s, oldest sample allowed in the fit


class LeadSpeedSlope:
  """Per-track history of (time, lead speed) at the radar's own update rate."""
  def __init__(self):
    self.t: list[float] = []
    self.v: list[float] = []
    self.last = None

  def update(self, t: float, d_rel: float, v_rel: float, v_lead: float) -> float | None:
    if self.last is not None and (d_rel, v_rel) == self.last:
      return self.value()                       # same measurement seen again at our 20 Hz tick
    self.last = (d_rel, v_rel)
    if self.t and t - self.t[-1] > LEAD_SPEED_SLOPE_MAX_GAP:
      self.t, self.v = [], []
    self.t.append(t)
    self.v.append(v_lead)
    if len(self.t) > LEAD_SPEED_SLOPE_N:
      self.t.pop(0)
      self.v.pop(0)
    return self.value()

  def value(self) -> float | None:
    if len(self.t) < LEAD_SPEED_SLOPE_N or self.t[-1] - self.t[0] > LEAD_SPEED_SLOPE_MAX_SPAN:
      return None
    tm = sum(self.t) / len(self.t)
    vm = sum(self.v) / len(self.v)
    den = sum((x - tm) ** 2 for x in self.t)
    if den < 1e-6:
      return None
    a = sum((x - tm) * (y - vm) for x, y in zip(self.t, self.v, strict=True)) / den
    lo, hi = RADAR_LEAD_ACCEL_CLIP
    return min(max(a, lo), hi)
