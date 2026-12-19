"""A moving car the radar has on the model's own path, which the model's lead head does not report.

radard only starts following a new moving car once the model's lead probability passes 0.5. On curves
that comes late or not at all: of 99 frames where a car was truly in our lane on a curve (by the path
we went on to drive) and the model's probability was under 0.5, the model's own *lead* estimate sat a
median 1.1 m off its own path -- as far as an adjacent-lane car's does -- so neither probability nor
lead position can be fixed after the fact (weight-space edits and calibrators both failed, 12/18).

The model's *path* is not the problem. Against the path actually driven (900 segments): at curve
entry it is within 1.5 m at 60 m ahead 94% of the time engaged (86% driving manually). And a radar
track's lateral position against that path separates lanes cleanly (moving tracks, age > 1 s):

                          truly in our lane      truly another lane
  curve      8-40 m            96%                   0.1%
  curve     40-60 m            95%                   0.6%
  curve     60-90 m            78%                   2.2%
  straight  8-90 m          91-99%                   0.0%
  curve, model p < 0.5         59%                    --

So: a measured radar track that has moved like a vehicle and has stayed on the model's path for
COMMIT frames is a lead, whatever the probability. Only used when nothing better is: radard has no
radar-matched lead, or this one is nearer than the vision-only one it does have.

Letting go matters as much as taking hold. A committed track is dropped at once when, nearer than
LEAVING_RANGE, it is past LEAVING_OFFSET and moving outward (a car leaving the lane: holding those
0.5 s longer braked 0017 seg 4 at -3.35 instead of -3.17 for the stopped car it uncovered, and on
0235 seg 13 slowed for a departing car then re-accelerated toward the queue behind it). Further out
the model's path itself swings that much on a bend, and the same rule there undid half the gain.

Closed loop (closedloop_sim.py, radard re-run, off / on), 12/18:
  curve frames with a car truly in our lane and camera p < 0.5 (91): lead at that car 31% -> 49%
  all curve frames with a car in lane (2074): lead present 97.1% -> 98.2%
  frames with only an adjacent-lane car, or nothing, in front (5636): unchanged (4.8/13.9/8.1/3.2%)
  121 engaged stop approaches: none braked harder than +0.09 m/s^2; 7 softer
  226 random segments (3.0 h): 8 changed by > 0.1 -- 0270 seg 18 kept braking for a car 9-11 m
    ahead straddling our lane that radard dropped (the driver then braked at -6.6 to a stop);
    0206 seg 2 braked to -2.10 instead of -1.44 for 1 s for a car at 21 m drifting out of the lane
    (the driver did not brake). The other six within 0.25 of peak braking.
  follow_regression (12 hard-brake scenes, 12 launches, 16 scenarios): identical.
"""
FORCE: bool | None = None  # tests / closedloop_sim: overrides the RadarOnPath param when not None

MAX_PATH_OFFSET = 1.2      # m from the model's path at the track's distance, to count
RELEASE_OFFSET = 1.8       # m, once committed: how far it may wander and still count
LEAVING_OFFSET = 1.5       # m: past this, and moving outward, a committed track is let go at once --
LEAVING_DRIFT = 0.5        # m further out than LEAVING_FRAMES ago: a car leaving the lane, not a path
LEAVING_FRAMES = 10        #   that wobbles on a bend (otherwise evidence decays over ~0.5 s)
LEAVING_RANGE = 40.0       # m: only nearer than this. Further out on a bend the model's path itself
                           # swings by that much within 0.5 s; applied there it undid half the gain.
DROP_OFFSET = 2.5          # m: this far off the path a committed track is let go regardless
NEAR_RANGE = 60.0          # m; beyond it the path is less sure, so the offset limit shrinks
FAR_OFFSET = 0.9           # m, the limit at FAR_RANGE
RANGE = (8.0, 90.0)        # m
MIN_V_LEAD = 3.0           # m/s, the track's own speed: a vehicle, not a structure
MIN_V_EGO = 4.0            # m/s; below it the low-speed override already handles what is ahead
MIN_CNT = 20               # frames the track has existed
COMMIT = 10                # frames of evidence to latch (0.5 s)
COUNT_MAX = 20             # frames of evidence kept


def max_offset(d_rel: float, committed: bool) -> float:
  if committed:
    return RELEASE_OFFSET
  if d_rel <= NEAR_RANGE:
    return MAX_PATH_OFFSET
  f = min((d_rel - NEAR_RANGE) / max(RANGE[1] - NEAR_RANGE, 1e-3), 1.0)
  return MAX_PATH_OFFSET + f * (FAR_OFFSET - MAX_PATH_OFFSET)


def corroborated(v_ego: float, track, committed: bool) -> bool:
  if v_ego < MIN_V_EGO or not track.measured or track.cnt < MIN_CNT:
    return False
  if track.vLead < MIN_V_LEAD or not (RANGE[0] < track.dRel < RANGE[1]):
    return False
  return abs(track.pathOffset) < max_offset(track.dRel, committed)


def update(v_ego: float, tracks: dict, count: bool = True):
  """Count the evidence on every track; returns the nearest latched one, or None."""
  best = None
  for t in tracks.values():
    n = getattr(t, 'on_path_count', 0)
    committed = getattr(t, 'on_path', False)
    if count:
      hist = getattr(t, 'on_path_hist', None)
      if hist is None:
        hist = t.on_path_hist = []
      off = abs(t.pathOffset)
      hist.append(off)
      del hist[:-(LEAVING_FRAMES + 1)]
      leaving = t.dRel < LEAVING_RANGE and off > LEAVING_OFFSET and len(hist) > LEAVING_FRAMES and off - hist[0] > LEAVING_DRIFT
      if committed and t.measured and (leaving or off > DROP_OFFSET):
        n = 0
      elif corroborated(v_ego, t, committed):
        n = min(n + 1, COUNT_MAX)
      else:
        n = max(n - 2, 0)   # the path itself wobbles on a bend: ride out a brief excursion
      if n >= COMMIT:
        committed = True
      elif n == 0:
        committed = False
      t.on_path_count, t.on_path = n, committed
    if committed and t.measured and (best is None or t.dRel < best.dRel):
      best = t
  return best
