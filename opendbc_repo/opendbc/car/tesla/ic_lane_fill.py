"""Fill in ego lane lines the factory camera dropped but openpilot's model still sees, on the AP1
cluster only.

Measured 12/04 over five commutes (1.46 h above 18 km/h): on highways the two agree to within 1%,
but in town the factory drops a line openpilot holds at p >= 0.8 in 10-17% of frames, which is
the cluster's line going faint while openpilot is plainly tracking it. Where both see the lines
the geometry agrees to 2 cm, so only the per-line "seen" verdict is changed, never the shape.

Two places carry that verdict, and it is not yet known which one the cluster fades on, so both
are filled: DAS_lanes' DAS_left/rightLineUsage (FUSED = 2) and DAS_telemetry mux 0's
DAS_telLeft/RightMarkerQuality (3 = good). They agree in 96% of factory frames.

openpilot's model flickers far more than the factory's tracker does, so a line is filled only
after the model has held it for FILL_ON_S, and kept until its probability falls below
FILL_OFF_PROB. A line the factory marks BLACKLISTED is its own deliberate rejection and is left
alone.
"""

FILL_ON_PROB = 0.8
FILL_OFF_PROB = 0.6
FILL_ON_S = 0.3

USAGE_FUSED = 2
USAGE_BLACKLISTED = 3
QUALITY_GOOD = 3

LANE_USAGE = ("DAS_leftLineUsage", "DAS_rightLineUsage")
MARKER_QUALITY = ("DAS_telLeftMarkerQuality", "DAS_telRightMarkerQuality")


class IcLaneFill:
  def __init__(self, dt: float):
    self.dt = dt
    self.on = [False, False]
    self.held = [0.0, 0.0]

  def update(self, probs) -> None:
    """probs: openpilot's (left, right) ego line probabilities, or None when there is no fresh model."""
    for i in range(2):
      p = None if probs is None else probs[i]
      if p is None:
        self.on[i] = False
        self.held[i] = 0.0
        continue
      if p >= FILL_ON_PROB:
        self.held[i] += self.dt
        if self.held[i] >= FILL_ON_S:
          self.on[i] = True
      else:
        self.held[i] = 0.0
        if p < FILL_OFF_PROB:
          self.on[i] = False

  def lanes(self, values: dict) -> dict:
    out = dict(values)
    for i, key in enumerate(LANE_USAGE):
      if self.on[i] and int(out.get(key, USAGE_FUSED)) not in (USAGE_FUSED, USAGE_BLACKLISTED):
        out[key] = USAGE_FUSED
    return out

  def telemetry(self, values: dict) -> dict:
    out = dict(values)
    if int(out.get("DAS_telemetryMultiplexer", -1)) != 0:
      return out
    for i, key in enumerate(MARKER_QUALITY):
      if self.on[i] and int(out.get(key, QUALITY_GOOD)) < QUALITY_GOOD:
        out[key] = QUALITY_GOOD
    return out
