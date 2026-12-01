from unittest.mock import patch

from opendbc.car import car_helpers
from opendbc.car.structs import CarParams

EPS = b'1057658-00-00B' + b'\x00' * 10


def fw(brand):
  f = CarParams.CarFw(ecu=CarParams.Ecu.eps, fwVersion=EPS, address=0x730, responseAddress=0x738, brand=brand)
  f.request = [b'\x22\xf1\x88']
  return f


ECUS = frozenset({(0x738, None, 0)})


def run(answers, ecus=(ECUS,)):
  """answers: what each successive ordered FW query returns; ecus: what each successive presence check finds."""
  calls = []
  probes = []

  def present(*args, **kwargs):
    probes.append(1)
    return set(ecus[min(len(probes), len(ecus)) - 1])

  def ordered(*args, **kwargs):
    calls.append(1)
    return answers[min(len(calls), len(answers)) - 1]

  with patch.object(car_helpers, 'get_vin', lambda *a, **k: (-1, -1, '0' * 17)), \
       patch.object(car_helpers, 'get_present_ecus', present), \
       patch.object(car_helpers.time, 'sleep', lambda s: None), \
       patch.object(car_helpers, 'get_fw_versions_ordered', ordered), \
       patch.object(car_helpers, 'can_fingerprint', lambda *a, **k: (None, {})):
    fp, _, _, _, source, _ = car_helpers.fingerprint(lambda *a, **k: [], lambda *a: None, lambda *a: None, None)
  return fp, source, len(calls), len(probes)


def test_a_missed_tesla_window_is_asked_again():
  # the 11/10 07:06 start: the EPS reply landed under mazda/ford, not tesla
  fp, source, n, _ = run([[fw('mazda'), fw('ford')], [fw('tesla')]])
  assert fp == 'TESLA_MODEL_X_HW1' and source == CarParams.FingerprintSource.fw and n == 2


def test_a_good_first_answer_is_not_repeated():
  assert run([[fw('tesla')]])[2] == 1


def test_retries_are_bounded():
  fp, _, n, _ = run([[fw('mazda')]])
  assert fp is None and n == 1 + car_helpers.FW_QUERY_RETRIES


def test_an_eps_busy_at_wake_is_checked_for_again():
  # 12/01 000002f1: the car's own ECU read the EPS part numbers over our presence check, nothing answered
  fp, source, n, probes = run([[], [fw('tesla')]], ecus=(frozenset(), ECUS))
  assert fp == 'TESLA_MODEL_X_HW1' and source == CarParams.FingerprintSource.fw and probes == 2


def test_no_car_at_all_gives_up_after_the_retries():
  fp, _, _, probes = run([[]], ecus=(frozenset(),))
  assert fp is None and probes == 1 + car_helpers.FW_QUERY_RETRIES
