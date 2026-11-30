"""Every knob the tuning page serves must be packable: /api/settings builds all three tables in one
response, so a single knob with neither 'range' nor 'options' empties the whole settings page."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "tuning_server.py"


def _tables():
  for node in ast.parse(SRC.read_text()).body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("SETTINGS", "MAP_SETTINGS", "CARROT_SETTINGS"):
      yield node.targets[0].id, ast.literal_eval(node.value)


def test_every_knob_has_range_or_options():
  bad = [f"{name}.{k}" for name, table in _tables() for k, cfg in table.items() if "range" not in cfg and "options" not in cfg]
  assert not bad


def test_bool_knobs_offer_both_states():
  for _, table in _tables():
    for k, cfg in table.items():
      if cfg["type"] == "bool":
        assert {v for v, _ in cfg["options"]} == {0, 1}, k


def _hidden():
  for node in ast.parse(SRC.read_text()).body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "HIDDEN_KNOBS":
      return ast.literal_eval(node.value)
  return set()


def test_hidden_knobs_exist():
  # a typo here would silently leave a knob visible, or hide nothing
  known = {k for _, table in _tables() for k in table}
  assert _hidden() and not (_hidden() - known), _hidden() - known


class TestSendCompresses:
  """/api/vlog is ~500 KB of JSON; over the car's Wi-Fi sending it took 1 s of a 1.5 s page load (11/30)."""

  def send(self, body, accept='gzip, deflate', ctype='application/json'):
    import io, sys, types
    sys.modules.setdefault('av', types.ModuleType('av'))   # video decoding, absent off the device; unused here
    from openpilot.selfdrive.debug.tuning_server import Handler
    h = Handler.__new__(Handler)
    h.headers = {'Accept-Encoding': accept} if accept else {}
    h.wfile, sent = io.BytesIO(), []
    h.send_response = lambda code: sent.append(('status', code))
    h.send_header = lambda k, v: sent.append((k, v))
    h.end_headers = lambda: None
    h._send(200, body, ctype)
    return dict(sent), h.wfile.getvalue()

  def test_big_json_goes_gzipped(self):
    import gzip
    body = '{"rows": [' + ','.join('{"t": %d, "v": 12.6}' % i for i in range(5000)) + ']}'
    hdr, out = self.send(body)
    assert hdr['Content-Encoding'] == 'gzip' and int(hdr['Content-Length']) == len(out) < len(body) / 5
    assert gzip.decompress(out).decode() == body

  def test_small_or_unasked_or_binary_is_sent_as_is(self):
    big = 'x' * 10000
    for kw in (dict(body='{}'), dict(body=big, accept=''), dict(body=big.encode(), ctype='video/mp4')):
      hdr, out = self.send(**kw)
      assert 'Content-Encoding' not in hdr and out == (kw['body'] if isinstance(kw['body'], bytes) else kw['body'].encode())
