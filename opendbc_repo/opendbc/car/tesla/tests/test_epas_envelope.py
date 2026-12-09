"""The angle cap under the HW1 EPAS's HIGH_ANGLE_REQ rejection (epas_envelope.py)."""
import numpy as np
import pytest

from opendbc.car import gen_empty_fingerprint
from opendbc.car.lateral import apply_steer_angle_limits_vm
from opendbc.car.tesla import epas_envelope
from opendbc.car.tesla.carcontroller import CarController
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CAR, DBC, CarControllerParams
from opendbc.car.vehicle_model import VehicleModel

KPH = 1 / 3.6

# Every HIGH_ANGLE_REQ exit while engaged: (km/h, |command|, |actual| at the exit, deg)
REJECTED = [(28.6, 150.0, 197.9), (29.3, 170.6, 169.6), (30.0, 164.7, 167.1), (30.9, 181.8, 157.5), (31.3, 174.2, 156.3),
            (43.9, 84.8, 75.9), (44.2, 90.1, 86.8), (53.7, 72.9, 61.7), (54.0, 68.7, 54.4), (54.0, 63.6, 58.2),
            (54.5, 64.5, 58.9), (62.7, 49.7, 45.4)]
# The largest actual angle the EPAS held, per 1 km/h, with a command it accepted and kept active for
# >= 1 s after: (km/h, |actual| deg). Not the command: the command alone overlaps the rejections.
HELD = [(36.4, 118.3), (37.2, 115.2), (38.2, 114.7), (39.6, 100.8), (40.3, 88.8), (41.9, 92.6), (42.5, 76.9),
        (44.0, 73.2), (44.4, 73.2), (45.5, 80.0), (46.0, 67.2), (47.0, 61.8), (48.2, 56.2), (49.0, 51.6),
        (50.1, 50.7), (51.0, 44.9), (52.3, 40.8), (53.7, 51.9), (55.0, 48.2), (55.3, 48.3), (56.5, 38.3),
        (58.0, 46.7), (58.6, 47.5), (59.0, 46.9), (60.1, 44.2), (61.1, 43.4), (63.0, 42.1), (63.8, 42.5),
        (64.1, 42.3), (65.2, 38.9), (66.1, 37.8), (67.2, 36.0), (68.0, 33.2), (70.1, 31.4), (71.1, 28.8),
        (73.0, 34.8), (74.1, 27.5), (76.0, 36.0), (77.9, 27.2), (78.4, 34.3), (79.1, 32.3), (80.7, 27.2)]

# 12/07 (0308 seg 7): the interchange loop. (s from the dropout, vEgoRaw, actuators.steeringAngleDeg)
# straight off the log; at 0.0 the EPAS rejected -49.7 deg at 62.7 km/h and let go.
LOOP_0308 = [(-2.8, 19.14, -25.6), (-2.6, 18.95, -28.1), (-2.4, 18.72, -30.0), (-2.2, 18.56, -31.0),
             (-2.0, 18.42, -31.9), (-1.8, 18.28, -32.5), (-1.6, 18.20, -32.1), (-1.4, 18.12, -32.2),
             (-1.2, 18.09, -32.9), (-1.0, 18.06, -34.3), (-0.8, 17.98, -36.3), (-0.6, 17.94, -39.7),
             (-0.4, 17.81, -43.4), (-0.2, 17.66, -46.9), (0.0, 17.42, -49.7)]


@pytest.mark.parametrize("kph, cmd, actual", REJECTED)
def test_under_every_rejected_command(kph, cmd, actual):
  assert epas_envelope.max_angle(kph * KPH) < cmd


@pytest.mark.parametrize("kph, cmd, actual", [r for r in REJECTED if r[0] > 30.5])
def test_short_of_every_rejected_wheel_angle(kph, cmd, actual):
  """Not letting go comes first: the wheel at the cap stays short of anywhere it was dropped.
  (At 28.6-30.0 km/h the driver had the wheel at or past the command; there only the command is cut.)"""
  assert epas_envelope.max_angle(kph * KPH) <= 0.93 * actual + 0.05


@pytest.mark.parametrize("kph, deg", [h for h in HELD if h[0] >= 66.0])
def test_where_nothing_was_rejected_it_does_not_cut_what_was_held(kph, deg):
  assert epas_envelope.max_angle(kph * KPH) >= deg


def test_the_latched_tmp_fault_turns_are_capped_too():
  # 0x1f1 seg 8 and 0x237 seg 18: 108.5 and 109.4 deg at 40.7 / 40.2 km/h latched EAC_ERROR_TMP_FAULT
  assert epas_envelope.max_angle(40.2 * KPH) < 100.0


def test_every_rejection_was_past_what_was_held_nearby():
  """Why the table is fitted to the actual angle: by it, the two sides never overlap."""
  for kph, _, actual in [r for r in REJECTED if r[0] > 36.0]:   # HELD starts at 36 km/h
    nearby = [deg for v, deg in HELD if abs(v - kph) <= 0.75]
    assert nearby and actual > max(nearby)


def test_no_cap_below_where_anything_was_rejected():
  assert epas_envelope.max_angle(25 * KPH) >= 360.0
  assert epas_envelope.max_angle(0.0) >= 360.0


def test_monotonic_in_speed():
  caps = [epas_envelope.max_angle(v * KPH) for v in range(0, 160, 2)]
  assert all(b <= a for a, b in zip(caps, caps[1:]))


def test_symmetric_and_passes_small_angles():
  v = 63 * KPH
  assert epas_envelope.clip_angle(-80.0, v) == -epas_envelope.clip_angle(80.0, v)
  assert epas_envelope.clip_angle(12.3, v) == 12.3


def _replay_loop(cap: bool):
  """The carcontroller's order: cap the target, then the jerk/rate limits, at 50 Hz."""
  CP = CarInterface.get_params(CAR.TESLA_MODEL_X_HW1, gen_empty_fingerprint(), [], False, False, False)
  VM = VehicleModel(CP)
  ts = np.array([r[0] for r in LOOP_0308])
  last, out = LOOP_0308[0][2], []
  for t in np.arange(ts[0], ts[-1] + 1e-6, 0.02):
    v = float(np.interp(t, ts, [r[1] for r in LOOP_0308]))
    target = float(np.interp(t, ts, [r[2] for r in LOOP_0308]))
    if cap:
      target = epas_envelope.clip_angle(target, v)
    last = apply_steer_angle_limits_vm(target, last, v, last, True, CarControllerParams, VM)
    out.append((v, last))
  return out


def test_loop_0308_the_command_that_dropped_the_wheel_is_never_sent():
  sent = _replay_loop(cap=True)
  # what the EPAS rejected at 62.7 km/h -- the cap holds the command at or under 47 deg there
  assert max(abs(a) for _, a in sent) < 47.5
  assert all(abs(a) <= epas_envelope.max_angle(v) + 1e-6 for v, a in sent)


def test_loop_0308_without_the_cap_reaches_the_rejection():
  """Proves the replay is the event: uncapped, the same inputs reach the angle that was rejected."""
  assert max(abs(a) for _, a in _replay_loop(cap=False)) > 49.0


def test_loop_0308_the_cap_changes_nothing_before_the_last_half_second():
  capped, free = _replay_loop(cap=True), _replay_loop(cap=False)
  n_early = int(2.2 / 0.02)   # -2.8 .. -0.6 s
  assert capped[:n_early] == free[:n_early]


def test_wired_into_the_hw1_controller():
  """carcontroller.update has to call it for the HW1 cars, ahead of the rate limiter."""
  import inspect
  src = inspect.getsource(CarController.update)
  assert src.index("epas_envelope.clip_angle(target_angle") < src.index("apply_steer_angle_limits_vm(target_angle")
  assert "epas_envelope.clip_angle(angle_cmd" in src
  assert DBC[CAR.TESLA_MODEL_X_HW1]


def _sent_angles(lat_active, actual_deg, v_ego, frames=8):
  from opendbc.car import structs
  from opendbc.car.tesla.carstate import CarState
  from opendbc.car.tesla.values import TeslaFlags
  CP = CarInterface.get_params(CAR.TESLA_MODEL_X_HW1, gen_empty_fingerprint(), [], False, False, False)
  CP.flags = int(CP.flags) | int(TeslaFlags.COOP_STEER)   # how the car runs (TeslaCoopSteer=1)
  cc = CarController(DBC[CAR.TESLA_MODEL_X_HW1], CP)
  CS = CarState(CP)
  out = structs.CarState.new_message()
  out.vEgoRaw = out.vEgo = v_ego
  out.steeringAngleDeg = actual_deg
  out.steeringTorque = -3.0
  out.steeringPressed = True
  CS.out = out.as_reader()
  CC = structs.CarControl.new_message()
  CC.latActive = CC.enabled = lat_active
  CC.actuators.steeringAngleDeg = actual_deg
  sent = []
  for f in range(frames):
    _, sends = cc.update(CC.as_reader(), CS, f * 10_000_000)
    sent += [-(((d[0] & 0x7f) << 8 | d[1]) * 0.1 - 1638.35) for a, d, _ in sends if a == 0x488]
  return sent


def test_disengaged_frame_echoes_the_wheel_past_the_envelope():
  """Route 030c (12/09): the driver turned to 95.6 deg at 40 km/h with openpilot off. The coop clip
  sent 91 deg instead of the measured angle, and the EPAS latched EAC_INHIBITED (HIGH_ANGLE_REQ)
  until the car was power-cycled -- 'Autosteer unavailable' for the whole commute."""
  actual = 95.6
  assert actual > epas_envelope.max_angle(40.3 * KPH)
  sent = _sent_angles(False, actual, 40.3 * KPH)
  assert sent and all(abs(a - actual) < 0.2 for a in sent)


def test_engaged_frame_still_capped():
  sent = _sent_angles(True, 95.6, 40.3 * KPH, frames=400)
  assert max(abs(a) for a in sent) <= epas_envelope.max_angle(40.3 * KPH) + 0.1
