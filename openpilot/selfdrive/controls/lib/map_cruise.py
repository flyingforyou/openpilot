"""Automatic cruise setpoint from the car's own navigation map.

The Tesla gateway broadcasts three views of the road ahead, and they do not agree about when the
road changes. Measured over a 26-minute drive (27 segments, route 00000030), leaving a freeway:

    t+0.0s   UI_rampType        0 -> 2      (off-ramp)
    t+0.0s   UI_baseMapSpeedLimitMPS 29 -> 0 (m/s; "the map has no limit for this piece of road")
    t+0.8s   UI_roadClass       1 -> 4      (freeway -> arterial)
    t+11.0s  UI_controlledAccess 1 -> 0
    t+15.0s  UI_mapSpeedLimit   65 -> 40 mph

Seventy-five seconds separate the first signal from the last, and for all seventy-five of them
UI_mapSpeedLimit still said 65 mph -- through the ramp, through a full stop, and onto a 40 mph
surface street. Anything that reads the posted limit alone and sets cruise from it would have
held a freeway setpoint down an exit ramp. That single observation is what this module is shaped
around: the posted limit is the *slowest* signal the car has, so it is used for confirmation, and
the fast signals decide when to stop believing it.

Three ideas do the work:

  * baseSpeedLimit before mapSpeedLimit. Across all six limit changes in that drive it led the
    posted band by 0 to 14.6 seconds and never once lagged, and it is a real number in m/s rather
    than a "less than or equal to" band.

  * roadClass cross-checks the limit. A 65 mph limit reported while roadClass says arterial is a
    limit belonging to a road we already left. Over the whole drive that contradiction held for
    96 seconds, and all 96 were the two ramps -- no false positives anywhere else.

  * fleetSplineSpeed carries the ramp. It is indexed by position along the road spline rather
    than by road segment, so it sweeps continuously where a posted limit can only step. Down the
    off-ramp it read 51 -> 45 -> 41 -> 40 -> 36 -> 29 mph, leading the driver's own speed by four
    to eight seconds the whole way; up an on-ramp it swept 21 -> 73 mph, staying 8-15 mph ahead
    of the car. It is what the fleet actually does here, which on a ramp is the only description
    of the road that exists.

What comes out replaces the cruise target outright, up as well as down, bounded by a configured
ceiling. It has to be the ceiling and not the stalk: this car is pcmCruise, so v_cruise *is* the
stalk value, and capping the map with it would mean the setpoint could never exceed whatever was
dialled in on the last street -- reaching a freeway with 30 mph on the stalk would hold 30. Asking
the driver to pre-set 80 mph before pulling out of a residential street is not a feature, it is
the same manual work with extra steps.

So the bound is TeslaMapAutoSpeedMax, set once, and the map moves freely underneath it. The stalk
is the trigger rather than a setpoint: engaging cruise hands the road to the map, and from there
the map owns the number. The curve controller sits downstream and lowers the result further,
which is what keeps a map limit from being carried into a corner it does not fit.
"""
from enum import IntEnum

import numpy as np

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL


class MapCruiseState(IntEnum):
  off = 0        # disabled, or no usable map data at all
  mapped = 1     # a posted limit we believe, cross-checked against road class
  ramp = 2       # on a ramp: no posted limit applies, following what the fleet does here
  unmapped = 3   # no limit and no ramp: coasting on the last value under a road-class ceiling
  curve = 4      # the model's curvature says this corner needs less than the limit allows


# Fastest limit each road class can plausibly post, m/s. Sized from the observed pairings
# (class 1 <-> 65 mph, class 4 <-> 40/45, class 5 <-> 25/30, class 6 <-> 5/25/30) plus a margin,
# so an honest limit is never rejected and a limit left over from the previous road is. Classes
# absent here -- including 0, "unknown" -- impose no ceiling.
CLASS_CEILING = {
  1: 75 * CV.MPH_TO_MS,  # freeway / controlled access
  4: 50 * CV.MPH_TO_MS,  # arterial
  5: 35 * CV.MPH_TO_MS,  # collector
  # 35, not 30. The original sizing had class 6 posting 5/25/30, so 30 looked like the top of
  # the range; over 421k frames since, **35 is the most common limit on a class-6 road** -- 9725
  # frames against 8378 for 30. Rejecting it threw away the commonest residential limit as stale,
  # and the unmapped fallback then held the target wherever it already was: a measured minute at
  # 25 mph on a 35 mph road. Exactly 35 rather than 35-plus-a-margin, because this number is also
  # the cap the fallback holds under, and _with_offset crosses from +5 to +10 at 40 -- a ceiling
  # of 40 would quietly let an unmapped residential street target 50.
  6: 35 * CV.MPH_TO_MS,  # local / residential
}

RAMP_ON = 1
RAMP_OFF = 2
# On an on-ramp the posted limit is usually still the road being left, and the cap at the end of
# update() -- "the posted limit has the last word" -- held the car to it. The ramp branch already
# targets the fleet's speed at this point of the ramp; the cap then took it back. 11/04 and 11/10
# (0244 seg 16, 0261 seg 14, the same ramp: posted 35, cap 40 mph): the car reached 64 km/h and sat
# there for 6-7 s of the acceleration lane with the fleet at 79-86 km/h and the freeway at 105, and
# the driver took the pedal both times.
#
# With this the fleet's speed is allowed past the posted cap while the on-ramp flag is set; the
# configured ceiling, the curve cap and the lead still apply. Replayed over the 50 on-ramps of routes
# 0201-0263 (driver's own speed, so the target only): 35 get a higher target, for a median 11.9 s and
# by up to a median 21 km/h; on the other 15 the map already shows the freeway's limit and the fleet
# sits under its cap. In the 10 s after every ramp the output is identical. Closed loop on the two
# above: 64 -> 85 km/h where the driver stepped in, the turn onto the ramp unchanged; in a queue on the
# ramp (024a seg 18, 024c seg 19) the lead decides and the speed differs by under 1 km/h.
RAMP_ON_FLEET_CAP = True

# What is held on a road with no usable limit is whatever the target last was, and after an off-ramp
# that is the ramp's last, slowest fleet speed. 10/31 and 11/08 (022e seg 18, 0256 seg 20, the same
# exit): off the ramp, a right turn onto a class-5 road whose limit read 45 mph for 8 s -- over the
# class's 35, so rejected as the road behind -- and the target stayed at the ramp's 28 km/h with the
# fleet at 65-68; the driver took the pedal from 28 to 65 both times. The hold could only ever keep or
# lower. With this the fleet's speed here may raise it, under the same class ceiling (and offset) an
# honest limit would get, and after the usual dwell.
HOLD_FLEET_RAISE = True

# Slowing for an exit before the ramp flag. rampType turns to 2 at the gore and the fleet's speed
# steps down with it -- 120 -> 85-99 km/h in one frame -- so the car reached the ramp at motorway
# speed and braked there: over the motorway exits of routes 0201-0263 taken engaged with nothing
# ahead (11), it crossed the gore a median 22.6 km/h above the fleet and braked past -2.5 m/s^2 on 4;
# driving them himself the driver crosses it 9.5 above, and on 6 of 26 he braked before the flag.
#
# UI_nextBranchDist counts the last 300 m to the next branch and reaches 0 where the flag turns
# (8 exits of routes 0253-0263, every one). It counts for exits that are passed too -- 52 of 60 --
# so the driver's right blinker in the EXIT_BLINKER_S before is what says this one is being taken
# (5 of the 8 taken, 3 of the 52 passed; a left blinker after it takes it back). Then the output is
# held under the speed from which EXIT_DECEL reaches EXIT_GORE_SPEED at the gore. The cluster's MAX
# (v_ceiling) is left alone: it is a profile, not a setpoint. Passing after all, the count returns to
# 300 and the cap goes with it.
EXIT_PREDECEL = True
EXIT_GORE_SPEED = 100.0 / 3.6   # the driver's own gore speed: the fleet's ~93 km/h there + 9.5
EXIT_DECEL = 0.7                # m/s^2 of the profile; the driver's early braking is 0.5-1.0
EXIT_BLINKER_S = 30.0
EXIT_BRANCH_FAR = 300.0         # UI_nextBranchDist at or above this is "not counting"

# A higher target has to hold this long before the setpoint takes it. Covers the case
# where the map hands over to the next road a beat before the car is on it -- entering that
# freeway, the posted limit went 25 -> 65 mph while the car was still at 18 mph on the on-ramp.
RAISE_DWELL = 3.0
# ...and the dwell is for the road's limit, not for the curve cap lifting. Applied to both, every exit
# from a bend held the setpoint at the curve speed for RAISE_DWELL after the cap had let go (and on a
# road whose limit is rejected as stale, the "keep what we had" branch held the capped output, so the
# road setpoint itself sank to the corner speed): replayed
# over curve exits (10 engaged ones of 30-90 deg, radius 20-60 m, nothing ahead), the ceiling rose
# 1-3 s before the exit while the setpoint stayed at the corner speed until up to 1.5 s after it, and
# the plan held 0 to -0.1 on a straight road. The curve cap now applies straight to the output both
# ways; the planner's own turn limit (limit_accel_in_turns) still bounds acceleration in the bend.
CURVE_CAP_DWELL = False
# A limit that rises right after a bend the curve cap acted on is the road we just turned onto, not the
# map handing over early -- the dwell's case. Within CURVE_RECENT_S of the cap, the dwell is
# RAISE_DWELL_AFTER_CURVE. Replayed curve exits: speed gained in the first 3 s after the exit 12.9 ->
# 15.3 km/h median (a 90 deg turn onto a 45 mph road: 7.3 -> 15.2), peak lateral accel unchanged.
CURVE_RECENT_S = 5.0
RAISE_DWELL_AFTER_CURVE = 1.0

# The driver pressing the accelerator is the one input here that is not a guess about the road.
# Without this the map's number survives the override untouched, so the moment the pedal comes up
# the setpoint is still the low one and the car brakes away the speed just asked for -- on a road
# whose limit the map had not caught up with yet, that reads as the car undoing the driver.
#
# So the pedal raises the setpoint while it is down, and the raised value outlives the release.
# Not forever: a standing override is what pinned MAX to the last number dialled and stopped it
# following the road at all (see the stalk note further down). It expires, and a brake -- the
# driver saying the opposite -- ends it at once.
OVERRIDE_HOLD = 15.0

# How long a posted limit may go missing before the state actually changes. All four sources
# blink to zero for a frame or two while the map re-localises -- seg 0 of the reference drive did
# it twice in forty seconds -- and reacting to each blink makes the setpoint hunt.
LOSS_DEBOUNCE = 1.0

# Confidence floor for trusting a posted limit. UI_splineLocConfidence sat at 99 for essentially
# the whole drive and dipped only on genuine re-localisations, so this rejects little, but a
# limit read against the wrong road is exactly the failure worth refusing.
#
# Only enforced once the field has been seen alive. The 2026-10-17 car firmware update stopped
# filling UI_driverAssistRoadSign's map fields: the frames still arrive at 10 Hz, but confidence,
# baseMapSpeedLimit and the fleet quartiles all read 0 from then on, while mapSpeedLimit, mpp and
# fused carry on as before. Gating on a dead 0 rejected every posted limit, so the controller sat
# in 'hold' under the class ceiling -- 30-35 mph on a 65 mph road. gpsRoadMatch and the road-class
# cross-check still guard against a limit read for the wrong road.
MIN_CONFIDENCE = 60

# Slack on the class cross-check. Posted limits arrive as Float32 and the ceilings are computed
# in float64, so a 35 mph limit reaches us as 15.646400451660156 against a ceiling of
# 15.646400000000002 -- greater by 4.5e-7, which was enough to throw away every 35 on a
# residential road. Limits live on a whole-mph grid, so a mile an hour of slack is free.
CLASS_TOLERANCE = 1 * CV.MPH_TO_MS

# How far below the other sources baseSpeedLimit has to sit before it is treated as a bad match
# rather than as early news. The observed failures were 25 and 45 mph below; ordinary source
# disagreement is under 10.
OUTVOTED_MARGIN = 15 * CV.MPH_TO_MS
# ...and how closely those other sources have to agree with each other for their vote to count.
SOURCE_AGREEMENT = 5 * CV.MPH_TO_MS
# Base *above* agreeing others is outvoted too. It was left alone on the theory that it leads a rise,
# and that is not what it mostly does: 12/05 (02fa seg 9-11, 02fb seg 2-5) on 25 and 30 mph streets
# base read 30 and 35 while map, mpp and fused agreed on the sign, and the target sat at sign +10 for
# minutes. Over every drive since 11/01: 453 episodes of base above agreeing others; in 191 (76 min,
# median 14.5 s, up to 60 s) the others never followed, and with the others reading 25 base said
# 30 or 35 33% of the time. Where it did lead a real rise (262, median 1.5 s) the rise is held for
# RAISE_DWELL anyway. Any amount above counts: base is snapped to the sign's 5 mph grid.
BASE_ABOVE_MARGIN = 2 * CV.MPH_TO_MS

# Slowest the map is ever allowed to ask for. Below this it is the planner's stopping logic, the
# lead car or the curve controller doing the work -- not a speed limit.
MIN_TARGET = 20 * CV.KPH_TO_MS

# Hard ceiling over the posted limit, applied last and to everything -- the map's own target, a
# ramp's fleet speed, and the driver's stalk alike. It exists because the pieces above it can be
# argued into a number the road cannot justify: with cluster sync on, openpilot's own stalk
# presses were read as the driver disagreeing, that pinned the target to the stalk, and the two
# walked each other from 25mph up to the configured ceiling of 80. Nothing in the chain was
# anchored to the road. This is that anchor, and it is deliberately dumb.
#
# Only applied where there is a posted limit to measure against. On a ramp or an unmapped road
# there is nothing to add 10mph to, and clamping to a stale number there is worse than not
# clamping at all.
# How far over the posted limit to target, by the limit itself. A flat +10 is most of the limit
# again on a 25 zone, and the fleet does not drive it: over the whole log set, fleetSplineSpeed
# runs +4.1 over a 25 (359k samples) and +4.7 over a 35 (669k), against +7.7 over a 65 (1.6M).
# Two steps rather than a fitted curve -- the fleet signal carries traffic and intersections as
# well as pace, so it reads -7.1 on a congested 30 and +0.4 on a 55, and is not clean enough to
# justify anything finer.
# How far ahead the model's curvature is read for the curve cap, seconds. Sized when the fleet
# signal was the other half of this cap -- it leads a corner by a median 4.0s over 173 segments,
# and matching it kept the two inputs talking about the same bend. The fleet no longer caps here,
# but the number stands on its own: shorter and the cap arrives after the car is already in the
# corner, longer and a bend well down the road holds the straight before it down.
CURVE_LOOKAHEAD_T = 4.0
# Where that window starts. It used to start at 0, so the bend the car was still in held the target
# down until the wheel was nearly straight: through the last second of a tight turn the cap left
# 0-3 km/h of room while the turn-accel cap had already let go (median of 5 no-lead turns), and the
# car held its speed through the exit. Starting a little ahead it reads the road it is about to be
# on; the bend it is in is still the turn-accel cap's (limit_accel_in_turns, 1 s ahead).
# Closed loop over 15 tight turns since 10/31 (start 0 / 0.5 / 1.0 s): speed gained over the last
# 2 s of the turn +0.9 / +1.9 / +2.9 km/h, in the 2 s after it +8.6 / +10.5 / +10.5. Peak lateral
# accel moved only on the hardest turns, mid-turn: 4.52 -> 4.54 / 4.56 on the 0237 turn that
# latched EPAS TMP_FAULT. 0.5 s keeps the exit gain without adding to that.
CURVE_START_T = 0.5

# Where the map's own road-ahead cubic takes over from the model, metres.
#
# Both were scored the same way over route 00000073: what each predicted for a point d metres
# ahead, against the curvature the car was actually steering once it had driven those d metres
# (controlsState.curvature, which comes from the steering angle, so it is neither's own output).
# Under 60m the model is the more accurate of the two and should be -- it is pointed at the road.
# At 100m it has effectively stopped seeing bends: of 835 real ones it called 15%, against the
# map's 72%, and on the ones it did call its error was 78% higher. 60m is where they cross.
#
# The ordering holds on the other two routes measured (0000006e, 0000007d): the map wins at 100m
# on all three, and the model's recall there collapses everywhere -- 15%, 6%, 0%.
#
# The map earns the cap rather than just winning the comparison: at 100m its false-alarm rate on
# genuinely straight road is 1.1% at worst across the three, and the speed a cap driven off it
# would allow there is 58mph even at the 1st percentile -- below 45 on 0.07% of straights. It
# cannot make the car crawl, which is the only way a map source touching a speed cap goes wrong.
#
# What it is not, yet, is load-bearing. Replayed over all three routes at the default 3.0 m/s^2
# it binds below the speed actually driven on ~0% of frames; at 2.5 it binds on 0.2-0.3%, costing
# a median 3.5-5.4mph at around 75mph. None of those drives contains a highway bend tight enough
# to need it. This is a protection that did not have to fire, not one measured saving time.
MAP_CURVE_NEAR = 60.0

# ...except where the map's road-ahead cubic (0x2C8) is the tighter of the two inside MAP_CURVE_NEAR,
# which is the one place the average above hides. 12/07 (0308 seg 7, an interchange loop at 63 km/h):
# the model saw at most 0.011 1/m until ~1 s before the tight part (0.015-0.0165), so the cap held
# 61-66 km/h, the steering asked 4.5 m/s^2 and -49.7 deg, and the EPAS dropped out with HIGH_ANGLE_REQ.
# 0x2C8 had said 0.015-0.019 at 30-48 m two to three seconds earlier; its range there was 32-52 m, so
# the MAP_CURVE_NEAR window never opened and it was thrown away. Over every log (1.5M frames), the frames
# where the near map caps tighter than the model are 0.6% of the total; the load the car then actually
# met at its own speed was a median 3.0 m/s^2, and under 2.0 (a needless slowdown) on 2.5% of them, at a
# median 4.8 km/h. On tight city turns the cubic says little (median 0.09 of the real curvature), so
# the model still owns those -- this only ever adds.
MAP_CURVE_NEAR_2C8 = 20.0   # m; 5-35 all measured the same (needless 2.2-3.7%)
MAP_CURVE_NEAR_2C8_ENABLED = True

# The split sits between 45 and 50: 45 is as fast as city roads are posted here, and +10 on them
# (MAX 55 on a 45 arterial, 2026-11-03) was too much for the driver. Halfway, so a 45 that arrives
# as 45.0001 or 44.9999 after the m/s round trip lands on the same side either way.
OFFSET_SPLIT = 47.5 * CV.MPH_TO_MS
OFFSET_BELOW = 5 * CV.MPH_TO_MS
OFFSET_ABOVE = 10 * CV.MPH_TO_MS


class MapCruiseController:
  def __init__(self):
    self.enabled = False
    self.offset_ratio = 1.0
    self.offset_max = OFFSET_ABOVE   # TeslaMapSpeedOffset: the ladder, capped (0 = the sign itself)
    self.use_curve = True
    self.use_map_curve = True
    self.sync_cluster = False
    self.curve_lat_accel = 0.0
    self.v_max = 129 * CV.KPH_TO_MS

    self.state = MapCruiseState.off
    self.source = 'off'
    self.v_target = 0.0     # what the map says, before the caps below it
    self.v_ceiling = 0.0    # v_target after every cap: the number a cluster should show as MAX
    self.v_output = 0.0     # what is handed to the planner
    self.v_road_output = 0.0  # the dwelled road setpoint, before the curve cap
    self.curve_recent = 0.0   # s since the curve cap last acted, counting down from CURVE_RECENT_S
    self.raise_timer = 0.0
    self.loss_timer = 0.0
    self.last_posted = 0.0
    self.curve_from_map = False   # which of the two saw the bend that is capping
    self.v_override = 0.0         # speed the driver took with the pedal
    self.override_timer = 0.0
    # Has UI_splineLocConfidence ever been non-zero? Not cleared by reset(): it is a property of
    # the car's firmware, not of the drive. See MIN_CONFIDENCE.
    self.confidence_alive = False
    self.exit_decel = True          # TeslaMapExitDecel
    self.exit_blinker_t = 1e3       # s since the right blinker was last on
    self.exit_branch_raw = -1.0     # last UI_nextBranchDist seen
    self.exit_dist = -1.0           # m to the branch, dead-reckoned between its 10 m steps
    self.exit_latched = False       # this countdown is an exit being taken
    self.exit_cap = 0.0             # m/s the output is held under, 0 = not slowing for an exit


  def set_config(self, enabled: bool, offset_ratio: float,
                 v_max: float, use_curve: bool = True, sync_cluster: bool = False,
                 curve_lat_accel: float = 0.0, use_map_curve: bool = True,
                 offset_max: float = OFFSET_ABOVE, exit_decel: bool = True) -> None:
    if not enabled and self.enabled:
      self.reset()
    self.enabled = enabled
    self.offset_ratio = offset_ratio
    self.offset_max = max(0.0, offset_max)
    self.use_curve = use_curve
    self.sync_cluster = sync_cluster
    self.curve_lat_accel = curve_lat_accel
    self.use_map_curve = use_map_curve
    self.v_max = v_max
    self.exit_decel = exit_decel

  def reset(self) -> None:
    self.v_ceiling = 0.0
    self.v_road_output = 0.0
    self.state = MapCruiseState.off
    self.source = 'off'
    self.v_target = 0.0
    self.v_output = 0.0
    self.raise_timer = 0.0
    self.loss_timer = 0.0
    self.last_posted = 0.0
    self.curve_from_map = False
    self.v_override = 0.0
    self.override_timer = 0.0
    self.exit_branch_raw = -1.0
    self.exit_dist = -1.0
    self.exit_latched = False
    self.exit_cap = 0.0

  def _exit_cap(self, CS, nav, ramp: int, v_ego: float) -> float:
    """Speed to be under now so as to reach the gore at EXIT_GORE_SPEED, or 0.0 when no exit is being taken."""
    if CS.rightBlinker:
      self.exit_blinker_t = 0.0
    elif CS.leftBlinker:
      self.exit_blinker_t = 1e3
    else:
      self.exit_blinker_t = min(self.exit_blinker_t + DT_MDL, 1e3)

    raw = float(nav.nextBranchDist)
    counting = bool(nav.nextBranchRightOffRamp) and 0.0 <= raw < EXIT_BRANCH_FAR and ramp == 0 and int(nav.roadClass) == 1
    if not counting:
      self.exit_branch_raw = -1.0
      self.exit_dist = -1.0
      self.exit_latched = False
      return 0.0
    if raw != self.exit_branch_raw:
      self.exit_branch_raw = raw
      self.exit_dist = raw
    else:
      # the field steps 10 m about once a second; in between the car keeps moving
      self.exit_dist = max(self.exit_dist - v_ego * DT_MDL, max(raw - 10.0, 0.0))
    # Once a countdown has been taken up it is seen through: the blinker's age is asked once, when
    # the count is first seen with it, not again 2 s before the gore.
    if self.exit_blinker_t < EXIT_BLINKER_S:
      self.exit_latched = True
    elif CS.leftBlinker:
      self.exit_latched = False
    if not (EXIT_PREDECEL and self.exit_decel) or not self.exit_latched:
      return 0.0
    return float(np.sqrt(EXIT_GORE_SPEED ** 2 + 2.0 * EXIT_DECEL * self.exit_dist))

  def _posted_limit(self, nav) -> tuple[float, str]:
    """Best posted limit available, and where it came from. 0.0 if none is trustworthy.

    Ordered by how quickly each source admits the road has changed, which is the opposite of how
    precise each one looks. baseSpeedLimit is a plain m/s number and moves first; mapSpeedLimit is
    a band and moves last; mpp and fused sit in between and are only reached when the map itself
    has nothing, which in practice means a road the map does not know.
    """
    if nav.splineConfidence > 0:
      self.confidence_alive = True
    if (self.confidence_alive and nav.splineConfidence < MIN_CONFIDENCE) or not nav.gpsRoadMatch:
      return 0.0, 'none'

    # Being first is not the same as being right. Over three drives base agrees with the posted
    # band 91.6% of the time, but on 0.44% of frames it reads 15+ mph below every other source
    # while those agree with each other -- a class-4 road posting 65 with base claiming 40 or 20.
    # Believing it there put the car at 25 mph with the traffic around it doing far more.
    #
    # Dropped rather than replaced: the other sources are not thereby right either. A 65 on a
    # class-4 road is still refused by the cross-check below, and what the car falls back to is
    # the held target under that class's own ceiling -- which is the honest answer when no source
    # is trustworthy, and is not 25.
    #
    # Never on a ramp. Base dropping ahead of the others is exactly the early warning this module
    # was built around, and 539 of the observed frames were on off-ramps: overriding base there
    # would hold a freeway limit down an exit, which is the failure the whole file exists to
    # avoid.
    base = float(nav.baseSpeedLimit)
    others = [float(v) for v in (nav.mapSpeedLimit, nav.mppSpeedLimit, nav.fusedSpeedLimit) if v > 0.0]
    if (base > 0.0 and not nav.rampType and len(others) >= 2
        and (min(others) - base > OUTVOTED_MARGIN or base - max(others) > BASE_ABOVE_MARGIN)
        and max(others) - min(others) <= SOURCE_AGREEMENT):
      base = 0.0

    for value, name in ((base, 'base'), (nav.mapSpeedLimit, 'map'),
                        (nav.mppSpeedLimit, 'mpp'), (nav.fusedSpeedLimit, 'fused')):
      if value > 0.0:
        return float(value), name
    return 0.0, 'none'

  def _limit_offset(self, limit: float) -> float:
    """How far over this limit to sit. See OFFSET_SPLIT.

    **The driver's offset configured in the car is deliberately not consulted here.** It arrives
    as `navMap.speedOffset` (UI_userSpeedOffset) and this module ignores it on purpose -- nothing
    reads that field, and nothing should start. It is one number for every road, which is the
    thing this ladder exists to fix: on this car it reads +10 in 99.9% of logged frames, so
    honouring it would only ever mean "ignore the ladder up to 45mph", which is exactly where the
    ladder matters most. Differentiating the offset by posted limit is the intended behaviour, so
    a target that sits +5 rather than +10 up to 45mph is correct and not a bug to chase.

    offset_max (TeslaMapSpeedOffset) caps the ladder from the page: 2026-11-03 the driver read MAX 55
    on a 45 road as the map being wrong, and asked for it to match the sign.
    """
    return min(OFFSET_ABOVE if limit >= OFFSET_SPLIT else OFFSET_BELOW, self.offset_max)

  def _with_offset(self, limit: float) -> float:
    """Posted limit -> what to actually target."""
    return limit * self.offset_ratio + self._limit_offset(limit)

  def _fleet_speed(self, nav) -> float:
    """What the fleet drives at this point on the road, 0.0 if nothing is reported.

    The spline value is preferred wherever it exists: it is sampled at the car's position along
    the road rather than averaged over the whole segment, so it is the only one of these that
    changes shape partway down a ramp. The quartile is the fallback for roads the spline has no
    coverage for, and the median gets a margin because half the fleet is above it by definition.
    """
    if nav.fleetSplineSpeed > 0.0:
      return float(nav.fleetSplineSpeed)
    if nav.fleetTopQuartileSpeed > 0.0:
      return float(nav.fleetTopQuartileSpeed)
    if nav.fleetMedianSpeed > 0.0:
      return float(nav.fleetMedianSpeed) * 1.15
    return 0.0

  def _curve_speed(self, curvature: float) -> float:
    """Fastest this corner may be taken, m/s, or 0.0 when the criterion is off.

    A corner of radius R taken at v asks v**2/R of the tyres sideways. Bounding that at
    curve_lat_accel gives sqrt(bound / curvature) as the speed it may be taken at. The bound
    sits near this car's measured p99 lateral acceleration (median 0.40, p99 3.43, p99.9 4.54,
    steering's own limit 5.0), so it binds on hairpins and essentially nowhere else.

    This exists because the fleet speed cannot see a hairpin: the spline is a segment average,
    so the tightest point is flattened. Measured at radius 31m the fleet said 28.5mph, this says
    21.4, and the car was actually driven through at 17.3.
    """
    if self.curve_lat_accel <= 0.0 or curvature <= 1e-5:
      return 0.0
    return float(np.sqrt(self.curve_lat_accel / curvature))

  def _map_curvature(self, nav, v_ego: float) -> float:
    """Tightest curvature the map's cubic puts past MAP_CURVE_NEAR, 1/m. 0.0 if it cannot say.

    The window starts where the model stops being the better source and ends at the same 4s
    horizon the model is read over, so both are describing the same stretch of road and the far
    edge stays a function of speed. Below about 33mph that horizon is inside MAP_CURVE_NEAR and
    the map contributes nothing, which is the intended answer rather than a gap: at town speed
    the model can see the whole distance that matters.

    The cubic's curvature, 2 c2 + 6 c3 x, is linear in x, so its extreme over the window is at
    one end or the other and two evaluations find it exactly.
    """
    if not self.use_map_curve:
      return 0.0
    near_2c8 = MAP_CURVE_NEAR_2C8 if MAP_CURVE_NEAR_2C8_ENABLED else MAP_CURVE_NEAR
    return max(self._cubic_curvature(nav.curvC2, nav.curvC3, nav.curvRange if nav.curvHealth > 0 else 0.0, v_ego, near_2c8),
               # The curve-speed-assist cubic (0x2E8) describes the same road with longer reach: against
               # the curvature later steered it held r 0.42 at 150 m where 0x2C8 fell to 0.05. Replayed
               # over every drive since 10/31 at 3.4 m/s^2 it bound on 0.16% of engaged >54 km/h frames,
               # 59 of 63 sampled binds ahead of a real curve (>= 2.0 m/s^2 within 150 m), median 7 km/h.
               self._cubic_curvature(nav.csaCurvC2, nav.csaCurvC3, nav.csaCurvRange, v_ego))

  @staticmethod
  def _cubic_curvature(c2: float, c3: float, curv_range: float, v_ego: float, near: float = None) -> float:
    if curv_range <= 0.0:
      return 0.0
    near = MAP_CURVE_NEAR if near is None else near
    # Never read past what the message says it describes; beyond that the cubic is extrapolation.
    far = min(v_ego * CURVE_LOOKAHEAD_T, float(curv_range))
    if far <= near:
      return 0.0
    c2, c3 = float(c2), float(c3)
    return max(abs(2.0 * c2 + 6.0 * c3 * near), abs(2.0 * c2 + 6.0 * c3 * far))

  def update(self, CS, v_ego: float, v_cruise_driver: float, curvature: float = 0.0) -> float:
    """Returns the cruise target in m/s, or 0.0 when the map has nothing to say.

    This is the target, not a cap: the caller uses it in place of the stalk value, so it raises
    the setpoint as well as lowering it. Everything that bounds it is in here -- the configured
    ceiling, the road-class cross-check, the dwell before any raise, and the per-limit offset.
    """
    nav = CS.navMap
    if not self.enabled or not nav.valid:
      self.reset()
      self.v_ceiling = 0.0
      return 0.0

    posted, source = self._posted_limit(nav)
    ceiling = CLASS_CEILING.get(int(nav.roadClass), 0.0)
    ramp = int(nav.rampType)

    # The cross-check. A posted limit above what this class of road can carry is a limit for the
    # road behind us, and holding it is precisely the failure this module exists to avoid.
    if posted > 0.0 and ceiling > 0.0 and posted > ceiling + CLASS_TOLERANCE:
      posted, source = 0.0, 'stale'

    # Debounce only a limit that vanishes, never one that appears: coming back is information,
    # going away for two frames usually is not. A limit rejected as stale skips the debounce --
    # that one is a decision, not a dropout.
    if posted > 0.0:
      self.loss_timer = 0.0
      self.last_posted = posted
    elif source != 'stale' and self.last_posted > 0.0 and self.loss_timer < LOSS_DEBOUNCE:
      self.loss_timer += DT_MDL
      posted, source = self.last_posted, 'blink'
    else:
      self.last_posted = 0.0

    fleet = self._fleet_speed(nav)

    if ramp in (RAMP_ON, RAMP_OFF) and fleet > 0.0:
      # A ramp has no posted limit of its own and the two roads it joins disagree, so neither is
      # usable. The fleet is, and on an off-ramp it is already decelerating before the car is.
      # No class ceiling here: road class is ambiguous for the whole length of a ramp (it read
      # "arterial" down the entire merge onto a 65 mph freeway), so a ceiling drawn from it would
      # cap the setpoint below merge speed at exactly the wrong moment.
      self.state = MapCruiseState.ramp
      self.source = 'ramp'
      target = fleet
      if ramp == RAMP_ON:
        # Never ask for less than the car is already doing while joining traffic.
        target = max(target, v_ego)
    elif posted > 0.0:
      self.state = MapCruiseState.mapped
      self.source = source
      target = self._with_offset(posted)
    else:
      # No limit, no ramp: an unmapped road, a parking lot, or the map still catching up. Keep
      # what we had but never above what this class of road can be, so a freeway setpoint cannot
      # survive onto a surface street even if the ramp was never flagged. The ceiling gets the
      # same offset treatment a posted limit would, or it would fight the driver's own offset
      # every time the map blinked.
      self.state = MapCruiseState.unmapped
      self.source = source if source == 'stale' else 'hold'
      # Keep the road's setpoint, not the output: the output carries the curve cap, and holding that
      # walked the road setpoint down to the corner speed in every bend on such a road (0x7d: a
      # rejected-as-stale limit, 72 km/h road, held at 31 km/h through the exit until the next
      # valid limit came back and then waited RAISE_DWELL on top).
      held = self.v_output if CURVE_CAP_DWELL else (self.v_road_output or self.v_output)
      target = held if held > 0.0 else v_cruise_driver
      if ceiling > 0.0:
        if HOLD_FLEET_RAISE and fleet > target:
          target = fleet
        target = min(target, self._with_offset(ceiling))

    # Curve deceleration, from what the fleet actually drives here.
    #
    # Curve deceleration, from the model's own curvature. This is the only geometry cap: it is
    # read at a point rather than averaged over a segment, so it lets go the moment the road
    # straightens. Across 10.3k on-ramp frames its median is 113mph and it binds 5.1% of the
    # time -- but on the 14.2% of those frames that are genuinely tight it says 27.3mph against
    # a fleet reading 38.6 and a car actually driven through at 27.8. That is the loop at the
    # start of an on-ramp, and leaving it to the driver's brake pedal is not a merge protection,
    # just a gap. It runs everywhere, ramps included.
    #
    # The fleet used to cap here too, on every non-ramp road, on the theory that it stands in for
    # the bends the point curvature misses. It does not: measured over 183k engaged non-ramp
    # frames from four drives, the correlation between lateral acceleration and
    # (fleetSplineSpeed - posted limit) is **+0.043** -- no relationship, and the wrong sign for
    # a curve signal. The fleet reads 3.4-6.2mph *above* the posted limit in every lateral-accel
    # band including the tightest, and the share of frames where it falls below the limit goes
    # *down* as the road tightens (22% under 0.25 m/s^2, 0% over 2.0). What it actually tracks is
    # traffic, lights and intersections, which the lead-following MPC already handles from the
    # radar. Applied as a cap it bound 93-97% of straight-road frames and cost a median 3.3mph on
    # free-flowing freeway, 11.7mph on a congested arterial -- there dragging the target below the
    # posted limit outright. So the fleet stays what it is good for: the ramp branch's own target,
    # where no posted limit applies and the segment average is the only signal there is.
    #
    # The map's own cubic joins the model here rather than replacing it, split by distance: the
    # model owns everything inside MAP_CURVE_NEAR, the map everything past it, and the cap takes
    # whichever of the two is tighter. Tighter is the safe direction -- curve speed falls as
    # curvature rises, so max() over the sources is min() over the speeds they would allow, and
    # a source that has nothing to say returns 0 and cannot raise the cap.
    road_target = target
    map_curvature = self._map_curvature(nav, v_ego)
    self.curve_from_map = map_curvature > curvature
    curvature = max(curvature, map_curvature)

    v_curve = self._curve_speed(curvature) if self.use_curve else 0.0
    if 0.0 < v_curve < target:
      target = v_curve
      self.state = MapCruiseState.curve
      self.source = 'curve'
      self.curve_recent = CURVE_RECENT_S
    else:
      self.curve_from_map = False

    # The configured ceiling is the only thing standing between the map and the throttle, so it
    # is applied to the target itself rather than anywhere further down, where a later rule could
    # step over it.
    self.v_target = float(np.clip(target, MIN_TARGET, self.v_max))

    # The stalk is the trigger, not a setpoint. Engaging cruise is how the driver hands this
    # road to the map; from there the map owns the number, and a later press is just how the
    # cluster's own MAX gets moved. Treating a press as a standing override is what pinned MAX
    # to the last number dialled and stopped it following the road at all.

    # What the last word may not cap below while merging: the car's own speed, and the fleet's at
    # this point of the ramp (RAMP_ON_FLEET_CAP).
    merge_floor = max(v_ego, fleet if RAMP_ON_FLEET_CAP else 0.0) if ramp == RAMP_ON else 0.0

    # Last word. Everything above this line can be walked somewhere the road does not support --
    # a stale hold, a ramp's fleet speed carried past the merge -- and the posted limit is the
    # only number here that comes from the road rather than from the loop. Same ladder as the
    # target's own offset, so the cap cannot be looser than what the map would have asked for.
    if posted > 0.0:
      # the merge guard outranks it: the posted limit on an on-ramp is the road being left, and
      # with +5 up to 45 a 45 arterial's cap (50) would otherwise hold a merge below the car's speed
      cap = max(posted + self._limit_offset(posted), merge_floor)
      if self.v_target > cap:
        self.v_target = float(max(MIN_TARGET, cap))
        self.source = 'capped'
    road_target = float(np.clip(road_target, MIN_TARGET, self.v_max))
    if posted > 0.0:
      road_target = float(max(MIN_TARGET, min(road_target, max(posted + self._limit_offset(posted), merge_floor if RAMP_ON_FLEET_CAP else 0.0))))

    # Everything above has had its say; what is left is the ceiling for this stretch of road.
    # Deliberately taken before the slew: the slew is how the car gets there, not how fast the
    # road allows. A cluster showing this is answering "how fast may I go here", which only
    # changes when the road does -- not every frame as the car catches up.
    self.v_ceiling = self.v_target

    # First frame with anything to say: start from the driver's set speed rather than from zero,
    # so engaging on a road we already know does not slew up from a standstill target.
    if self.v_output <= 0.0:
      self.v_output = max(min(v_cruise_driver, self.v_target), v_ego)
      self.v_road_output = max(min(v_cruise_driver, road_target), v_ego)

    # The setpoint is the answer, not the route to it. How fast the car closes on a new limit is
    # the planner's decision -- it has acceleration and jerk limits tuned for this car, and a
    # rate limit here only ever competes with them. It used to lose that competition badly:
    # SLEW_UP was 0.5 m/s^2 against CruiseMaxVals of 1.3-2.0, so a 45->55 change measured 11 s
    # to arrive while the cluster had shown the new number within half a second.
    #
    # What is still worth holding is the decision itself. A limit that rises has to stay risen
    # before it is believed, or the setpoint chases every flicker in the map; a limit that drops
    # is taken at once, because that one is not a suggestion. An off-ramp never gets the raise:
    # the limit of the road being left does not apply to the ramp. Merging is the opposite and
    # skips the wait, since reaching the speed of the road being joined is the whole point.
    # The accelerator, before the slew decides anything. While it is down the driver is choosing
    # the speed, so the setpoint follows them up immediately -- no dwell, since this is not the
    # map changing its mind. Braking is the driver saying the opposite and drops the override.
    if CS.brakePressed:
      self.v_override = 0.0
      self.override_timer = 0.0
    elif CS.gasPressed:
      self.v_override = max(self.v_override, v_ego)
      self.override_timer = OVERRIDE_HOLD
    elif self.override_timer > 0.0:
      self.override_timer -= DT_MDL
    if self.override_timer <= 0.0:
      self.v_override = 0.0

    # The dwell runs on the road's target alone; the curve cap is applied after it, instantly.
    dwell_target = self.v_target if CURVE_CAP_DWELL else road_target
    dwell = RAISE_DWELL_AFTER_CURVE if (self.curve_recent > 0.0 and not CURVE_CAP_DWELL) else RAISE_DWELL
    self.curve_recent = max(0.0, getattr(self, 'curve_recent', 0.0) - DT_MDL)
    if getattr(self, 'v_road_output', 0.0) <= 0.0:
      self.v_road_output = self.v_output
    if dwell_target < self.v_road_output:
      self.raise_timer = 0.0
      self.v_road_output = dwell_target
    elif dwell_target > self.v_road_output:
      if ramp == RAMP_OFF:
        self.raise_timer = 0.0
      else:
        self.raise_timer = dwell if ramp == RAMP_ON else self.raise_timer + DT_MDL
      if self.raise_timer >= dwell:
        self.v_road_output = dwell_target
    else:
      self.raise_timer = 0.0
    self.v_output = self.v_road_output if CURVE_CAP_DWELL else min(self.v_road_output, self.v_target)

    # The override floors the answer rather than replacing v_output, so the map keeps tracking the
    # road underneath and takes over again by itself once the hold runs out. Still bounded by the
    # configured ceiling -- the pedal may outrank the map, but not the number the driver set as
    # the most this should ever ask for.
    out = max(self.v_output, self.v_override) if self.v_override > 0.0 else self.v_output
    # The exit profile only ever lowers, never below the gore speed, and the pedal outranks it.
    self.exit_cap = self._exit_cap(CS, nav, ramp, v_ego)
    if self.exit_cap > 0.0 and self.v_override <= 0.0 and out > self.exit_cap:
      out = self.exit_cap
      self.source = 'exit'
    return float(np.clip(out, MIN_TARGET, self.v_max))
