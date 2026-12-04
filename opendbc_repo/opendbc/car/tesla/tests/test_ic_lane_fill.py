"""Filling ego lines the factory camera dropped, on the AP1 cluster. See ic_lane_fill.py."""
from opendbc.can import CANParser
from opendbc.car.tesla.ic_lane_fill import FILL_ON_S, IcLaneFill
from opendbc.car.tesla.tests.test_ic_integration import _carcontroller, _carstate, _cc
from opendbc.car.tesla.values import CAR

DT = 0.01
REJECTED, AVAILABLE, FUSED, BLACKLISTED = range(4)
LANES = {"DAS_leftLineUsage": REJECTED, "DAS_rightLineUsage": REJECTED, "DAS_virtualLaneC0": 0.105}


def held(probs, seconds):
  f = IcLaneFill(DT)
  for _ in range(round(seconds / DT)):
    f.update(probs)
  return f


def test_fills_only_after_the_model_has_held_the_line():
  assert held((0.95, 0.95), FILL_ON_S - 0.05).lanes(LANES) == LANES
  out = held((0.95, 0.3), FILL_ON_S + 0.02).lanes(LANES)
  assert out["DAS_leftLineUsage"] == FUSED and out["DAS_rightLineUsage"] == REJECTED
  assert out["DAS_virtualLaneC0"] == LANES["DAS_virtualLaneC0"]  # geometry is never touched


def test_hysteresis_keeps_a_line_through_a_dip_and_drops_it_below_off():
  f = held((0.95, 0.95), 1.0)
  f.update((0.7, 0.5))
  out = f.lanes(LANES)
  assert out["DAS_leftLineUsage"] == FUSED and out["DAS_rightLineUsage"] == REJECTED


def test_no_model_fills_nothing():
  f = held((0.95, 0.95), 1.0)
  f.update(None)
  assert f.lanes(LANES) == LANES


def test_leaves_the_factorys_blacklist_and_fused_alone():
  f = held((0.95, 0.95), 1.0)
  out = f.lanes({"DAS_leftLineUsage": BLACKLISTED, "DAS_rightLineUsage": AVAILABLE})
  assert out == {"DAS_leftLineUsage": BLACKLISTED, "DAS_rightLineUsage": FUSED}


def test_telemetry_fills_quality_on_mux_0_only():
  f = held((0.95, 0.95), 1.0)
  mux0 = {"DAS_telemetryMultiplexer": 0, "DAS_telLeftMarkerQuality": 0, "DAS_telRightMarkerQuality": 1}
  assert f.telemetry(mux0) == {**mux0, "DAS_telLeftMarkerQuality": 3, "DAS_telRightMarkerQuality": 3}
  mux8 = {"DAS_telemetryMultiplexer": 8, "DAS_telLeftMarkerQuality": 0, "DAS_telRightMarkerQuality": 1}
  assert f.telemetry(mux8) == mux8


def _decode(addr, dat):
  return int.from_bytes(dat, "little")


def test_controller_clones_every_telemetry_frame_bit_exact():
  """Panda blocks all of 0x3A9 while engaged, so a mux 8 frame must come back out unchanged."""
  fp = CAR.TESLA_MODEL_X_HW1
  cc = _carcontroller(fp)
  cp = CANParser("tesla_can", [("DAS_telemetry", 0)], 2)
  raw = [bytes.fromhex("08c60f9c347e058a"), bytes.fromhex("00cb130000000000")]
  cp.update([(1, [(0x3A9, d, 2) for d in raw])])
  frames = [dict(zip(cp.vl_all["DAS_telemetry"], row, strict=True))
            for row in zip(*cp.vl_all["DAS_telemetry"].values(), strict=True)]
  assert len(frames) == 2
  cs = _carstate(das_telemetry_frames=frames)
  sends = [s for s in cc.update_ic(_cc(), cs) if s[0] == 0x3A9]
  assert [s[1] for s in sends] == raw  # ic off: verbatim clones
  cc.ic_enabled = True
  cc.ic_lane_probs = (0.95, 0.1)
  for _ in range(40):
    sends = [s for s in cc.update_ic(_cc(), cs) if s[0] == 0x3A9]
  assert sends[0][1] == raw[0]
  # mux 0: left quality (bits 14-15) 0 -> 3, right (16-17) untouched
  assert _decode(0, sends[1][1]) == _decode(0, raw[1]) | (3 << 14)
