"""Closed-loop lateral replay with the real driving model.

The car in the simulation is allowed to leave the logged trajectory by a lateral offset e (m, + right)
and a heading psi (rad, + right). The camera frames are not re-rendered: the model's own warp matrix
is composed with the ground-plane homography for that pose, which is exact for the road surface.

  latsim.py <segment> [HOLD=0|1] [CLOSED=0|1] [TCLOSE=s] [EINIT=m] [E0=m] [PSI0=rad] [T0=s] [T1=s] [OUT=file.npz]

Needs, outside the repo: op-video/<segment>/{fcamera,ecamera}.hevc from the device, and in LATSIM_DIR
the model compiled for this CPU (compile_modeld.py --model-size 512x256 --camera-resolutions 1344x760
--frame-skip 4 on the device's driving_supercombo.onnx, DEV=CPU:LLVM) plus a clang for tinygrad.

Checked on 0000026b seg 8 (115 km/h, clean lines): open loop matches the log (corr 0.99); the drive
replayed closed-loop stays within 0.12 m of the logged path for 27 s; with the curve hold off the car
sits 0.24 m inside the bend (road data: 0.22); a 0.4 m step on a straight is back to 0.16 m after
1.5 s. It walks away where the lines are untidy (splits, merges), and no desire is fed, so keep lane
changes out of the window and allow 3 s of warm-up.
"""
import os, sys, bisect
S = os.environ.get('LATSIM_DIR', os.path.expanduser('~/.cache/latsim'))   # driving_tinygrad.pkl and clang/ live here
sys.path.insert(0, '/home/compiler/openpilot'); sys.path.insert(1, '/home/compiler/openpilot/tinygrad_repo')
import numpy as np

CC = os.environ.get('CC', f'{S}/clang/usr/lib/llvm-18/bin/clang')
# Which driving model to replay: 'stock' (driving_tinygrad.pkl) or a selector id whose artifact,
# compiled for this CPU, sits in LATSIM_DIR as <id>_driving_tinygrad.pkl.
MODEL = os.environ.get('LATSIM_MODEL', 'stock')


def _heavy():
  """The model runtime, imported on first use so that reading metrics costs nothing."""
  global log, messaging, LogReader, FrameReader, DT_CTRL, DEVICE_CAMERAS, view_frame_from_device_frame, calib_from_medmodel, calib_from_sbigmodel, rot_from_euler, get_nv12_info, clip_curvature, get_lat_smooth_seconds_dynamic, LaneCenteringController, M, fill_model_msg, PublishState, ModelConstants
  if 'M' in globals(): return
  os.environ.setdefault('DEV', 'CPU:LLVM')
  os.environ['CC'] = CC
  from openpilot.cereal import log, messaging
  from openpilot.tools.lib.logreader import LogReader
  from openpilot.tools.lib.framereader import FrameReader
  from openpilot.common.realtime import DT_CTRL
  from openpilot.common.transformations.camera import DEVICE_CAMERAS, view_frame_from_device_frame
  from openpilot.common.transformations.model import calib_from_medmodel, calib_from_sbigmodel
  from openpilot.common.transformations.orientation import rot_from_euler
  from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
  from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature, get_lat_smooth_seconds_dynamic
  from openpilot.selfdrive.controls.lib.lane_centering import LaneCenteringController
  from openpilot.selfdrive.modeld import modeld as M
  from openpilot.selfdrive.modeld.fill_model_msg import fill_model_msg, PublishState
  from openpilot.selfdrive.modeld.constants import ModelConstants
  M.modeld_pkl_path = lambda usbgpu: f'{S}/driving_tinygrad.pkl'
  M.open_file_chunked = lambda p: open(p, 'rb')
  # inputs live where the artifact was compiled: CPU, or e.g. DEV=AMD for this PC's iGPU (~40x faster)
  # (compile with WARP_DEV=CPU there: camera frames are wrapped host memory, which only the CPU warp can read)
  dev = os.environ['DEV'].split(':')[0]
  warp_dev = os.environ.get('WARP_DEV', dev)
  M.get_tg_input_devices = lambda name, usbgpu: {'WARP_DEV': warp_dev, 'QUEUE_DEV': dev}
  import pickle
  M.load_external_artifact = lambda model_id: pickle.load(open(f'{S}/{model_id}_driving_tinygrad.pkl', 'rb'))


ACT_DELAY, ACT_TAU = 0.20, 0.08       # measured: actual curvature follows the command 0.2-0.25 s late
FRAME_AGE = 0.05                      # the frame a model output belongs to was taken this long before


class Buf:
  def __init__(self, n): self.data = np.zeros(n, dtype=np.uint8)


def pack_nv12(dst, img, w, h):
  stride, y_height, _, _ = get_nv12_info(w, h)
  uv = stride * y_height
  d = dst.data
  d[:h * stride].reshape(h, stride)[:, :w] = img[:h * w].reshape(h, w)
  d[uv:uv + (h // 2) * stride].reshape(h // 2, stride)[:, :w] = img[h * w:h * w + (h // 2) * w].reshape(h // 2, w)


def warp(rpy, intrinsics, big, e, psi, height):
  """get_warp_matrix for a camera moved e to the right and turned psi to the right."""
  calib_from_model = calib_from_sbigmodel if big else calib_from_medmodel
  camera_from_calib = intrinsics @ view_frame_from_device_frame @ rot_from_euler(rpy)
  R = rot_from_euler([0.0, 0.0, psi])
  t = np.array([0.0, e, 0.0])
  H = (np.eye(3) + np.outer(t, [0.0, 0.0, 1.0]) / height) @ R     # calib frame: x forward, y right, z down
  return (camera_from_calib @ H @ calib_from_model).astype(np.float32)


LOGS = os.environ.get('OP_LOG_ROOT', '/home/compiler/openpilot/op-logs')
VIDEO = os.environ.get('OP_VIDEO_ROOT', '/home/compiler/openpilot/op-video')
COLS = ('t', 'v', 'dc_log', 'dc', 'lane_log', 'lane', 'e', 'psi', 'cmd', 'cmd_log', 'k_log', 'dk', 'hold', 'trim', 'act', 'closed', 'aim')


def available(seg=None):
  """What the replay needs and the repo does not carry."""
  ok = os.path.isfile(f'{S}/driving_tinygrad.pkl') and os.path.isfile(CC)
  if seg is not None:
    ok = ok and all(os.path.isfile(f'{VIDEO}/{seg}/{c}.hevc') for c in ('fcamera', 'ecamera')) and os.path.isfile(f'{LOGS}/{seg}/rlog.zst')
  return ok


def load(seg):
  _heavy()
  rl = f'{LOGS}/{seg}/rlog.zst'
  cs, ctl, mdl = [], [], []
  enc = {'img': {}, 'big_img': {}}
  st = dict(hold_driven=False, aim_driven=False, act=False, blk=False, v=0.0, roll=0.0, delay=0.3, rpy=None, height=1.37, dev='mici', sensor='os04c10')
  for m in LogReader(rl):
    w = m.which(); t = m.logMonoTime * 1e-9
    if w == 'initData':
      for kv in m.initData.params.entries:
        if kv.key == 'LaneCenteringCurveHold': st['hold_driven'] = bytes(kv.value) == b'1'
        if kv.key == 'LaneCenteringAim': st['aim_driven'] = bytes(kv.value) == b'1'
    elif w == 'carState':
      c = m.carState; st['v'] = c.vEgo; st['blk'] = bool(c.leftBlinker or c.rightBlinker)
    elif w == 'carControl': st['act'] = bool(m.carControl.latActive)
    elif w == 'lateralDelay': st['delay'] = m.lateralDelay.lateralDelay
    elif w == 'extrinsicsCalibration':
      st['rpy'] = np.array(m.extrinsicsCalibration.rpyCalib, dtype=np.float32)
      if len(m.extrinsicsCalibration.height): st['height'] = float(m.extrinsicsCalibration.height[0])
    elif w in ('vehicleParameters', 'liveParameters'): st['roll'] = getattr(m, w).roll
    # The road camera's index is narrowRoadEncodeIdx in this cereal. Until 11/30 this read 'roadEncodeIdx',
    # matched nothing, and the main camera fell back to frameId - 1200 * segment: 3 frames off the wide one
    # on 0270, 44 (2.2 s) on 0x2e0.
    elif w in ('narrowRoadEncodeIdx', 'roadEncodeIdx'): enc['img'][getattr(m, w).frameId] = getattr(m, w).segmentId
    elif w == 'wideRoadEncodeIdx': enc['big_img'][m.wideRoadEncodeIdx.frameId] = m.wideRoadEncodeIdx.segmentId
    elif w == 'controlsState':
      c = m.controlsState; ctl.append((t, c.curvature, c.desiredCurvature, st['v'], st['act'], st['blk'], st['roll']))
    elif w == 'modelV2' and st['rpy'] is not None:
      md = m.modelV2
      mdl.append(dict(t=t, fid=md.frameId, fidx=md.frameIdExtra, dc=md.action.desiredCurvature, v=st['v'], act=st['act'],
                      delay=st['delay'], rpy=st['rpy'].copy(), height=st['height'], eof=md.timestampEof,
                      lc=0.5 * (md.laneLines[1].y[0] + md.laneLines[2].y[0]),
                      lcs=str(md.meta.laneChangeState)))
  st['enc'] = enc
  return np.array(ctl), mdl, st


def run(seg, hold=None, closed=True, tclose=0.0, t0=0.0, t1=60.0, einit=0.0, e0=0.0, psi0=0.0, tune=None, aim=False):
  """Replay one window. hold=None uses what the drive had; aim runs lane_aim.LaneAim (the
  drives in the set had none); tune overrides lane_centering / lane_aim constants by name.
  Returns a dict of arrays (COLS), one row per model frame."""
  segn = int(seg.split('--')[-1])
  ctl, mdl, st = load(seg)
  if hold is None: hold = st['hold_driven']
  if tune:
    from openpilot.selfdrive.controls.lib import lane_centering, lane_aim
    for name, value in tune.items():
      mod = lane_aim if name.startswith('AIM_') else lane_centering
      assert hasattr(mod, name), name
      setattr(mod, name, value)
  tb = mdl[0]['t']
  vd = f'{VIDEO}/{seg}'
  fr = {'img': FrameReader(f'{vd}/fcamera.hevc', pix_fmt='nv12'), 'big_img': FrameReader(f'{vd}/ecamera.hevc', pix_fmt='nv12')}
  w, h = fr['img'].w, fr['img'].h
  dc = DEVICE_CAMERAS[(st['dev'], st['sensor'])]
  intr = {'img': dc.narrow_road.intrinsics, 'big_img': dc.wide_road.intrinsics}
  size = get_nv12_info(w, h)[3]
  bufs = {k: Buf(size) for k in fr}
  model = M.ModelState(w, h, False, MODEL)
  ps = PublishState(); prev_action = log.ModelDataV2.Action()
  lcc = LaneCenteringController()
  lat_smooth_dynamic = 0.0
  # the car, at 100 Hz on the controlsState time base
  e, psi = 0.0, 0.0
  placed = False
  pose_hist = []                                   # (t, e, psi)
  n_delay = int(round(ACT_DELAY / DT_CTRL)); dq = [0.0] * n_delay; lag = 0.0
  desired = None
  ci = bisect.bisect_left(ctl[:, 0], tb + t0)
  from openpilot.selfdrive.controls.lib.lane_aim import LaneAim, to_road_frame, lat_accel_ahead
  la = LaneAim()                                   # aim: the model is shown `bias` m to the right of where the car is
  bias = 0.0
  rows = []
  for k, mm in enumerate(mdl):
    ts = mm['t'] - tb
    if ts < t0: continue
    if ts > t1: break
    is_closed = closed and ts >= tclose
    if is_closed and not placed:
      e += einit; placed = True
    # the pose the frame was taken from
    if is_closed and pose_hist:
      tq = mm['t'] - FRAME_AGE
      recent = pose_hist[-40:]
      j = max(0, bisect.bisect_right([p[0] for p in recent], tq) - 1)
      _, ef, pf = recent[j]
    else:
      ef, pf = 0.0, 0.0
    ef += e0 + bias; pf += psi0
    for key in fr:
      fid = mm['fid'] if key == 'img' else mm['fidx']
      idx = st['enc'][key].get(fid, fid - 1200 * segn)
      pack_nv12(bufs[key], fr[key].get(int(np.clip(idx, 0, fr[key].frame_count - 1))), w, h)
    tf = {key: warp(mm['rpy'], intr[key], key == 'big_img', ef, pf, mm['height']) for key in fr}
    v = max(mm['v'], 0.0)
    lat_action_t = mm['delay'] + lat_smooth_dynamic + 0.05 + 0.025
    inputs = {'desire_pulse': np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32),
              'traffic_convention': np.array([1.0, 0.0]),
              'action_t': np.array([lat_action_t, 0.3 + 0.3 + 0.075], dtype=np.float32)}
    out = model.run(bufs, tf, inputs)
    lat_smooth_dynamic, _ = get_lat_smooth_seconds_dynamic(out, 0.13)
    if not mm['act']:
      prev_action.desiredCurvature = float(ctl[min(ci, len(ctl) - 1), 1])
    action = M.get_action_from_model(out, prev_action, lat_action_t, 0.675, v, lat_smooth_dynamic)
    prev_action = action
    msg = messaging.new_message('modelV2')
    fill_model_msg(msg, out, action, ps, mm['fid'], mm['fidx'], mm['fid'], 0.0, mm['eof'], 0.0, True)
    mv2 = msg.modelV2
    to_road_frame(mv2, bias)                       # as modeld publishes it
    # controller and car until the next model output
    t_next = mdl[k + 1]['t'] if k + 1 < len(mdl) else mm['t'] + 0.05
    while ci < len(ctl) and ctl[ci, 0] < t_next:
      tc, k_act_log, k_cmd_log, vc, act, blk, roll = ctl[ci]
      new = lcc.update(mv2.action.desiredCurvature, mv2, vc, True, 0.0, 1.0, bool(act), True, True, bool(blk), hold)
      if desired is None: desired = k_cmd_log
      desired, _ = clip_curvature(vc, desired, new, roll)
      if not act: desired = k_cmd_log
      if is_closed:
        dq.append(desired - k_cmd_log); d = dq.pop(0)
        lag += (d - lag) * DT_CTRL / ACT_TAU
        psi += vc * lag * DT_CTRL
        e += vc * psi * DT_CTRL
      pose_hist.append((tc, e, psi))
      ci += 1
    lc_sim = 0.5 * (mv2.laneLines[1].y[0] + mv2.laneLines[2].y[0])
    if aim and is_closed:
      bias = la.update(mv2.laneLines[1].y[0] - bias, mv2.laneLines[2].y[0] - bias, mv2.laneLineProbs[1], mv2.laneLineProbs[2], v, True,
                       bool(mm['act']), bool(ctl[min(ci, len(ctl) - 1), 5]), False, lat_accel_ahead(mv2))
    cj = min(ci, len(ctl) - 1)
    rows.append((ts, v, mm['dc'], action.desiredCurvature, mm['lc'], lc_sim, e, psi, desired if desired is not None else 0.0,
                 float(ctl[cj, 2]), float(ctl[cj, 1]), lag, lcc._hold, lcc._correction, mm['act'], is_closed, bias))
  r = np.array(rows, dtype=float)
  return {c: r[:, i] for i, c in enumerate(COLS)}


def _ma(x, n):
  k = np.ones(n) / n
  return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode='edge'), k, 'valid')


def metrics(r, bend_from=None):
  """What a window looked like once the loop was closed (and, for the bend figures, from `bend_from` s on)."""
  m = r['closed'] > 0
  if bend_from is not None: m &= r['t'] >= bend_from
  v2 = r['v'] ** 2
  lat = (r['k_log'] + r['dk']) * v2                      # the simulated car's lateral acceleration
  lat_log = r['k_log'] * v2
  side = np.sign(np.mean(r['dc_log'][m]))                # + is a bend to the right, and lane y + is right
  swing = lambda a: float(np.sqrt(np.mean((a - _ma(a, 100))[m] ** 2)))
  jerk = lambda a: float(np.sqrt(np.mean(np.gradient(_ma(a, 4), 0.05)[m] ** 2)))
  return dict(
    off_path=float(np.abs(r['e'][m]).max()),             # m from the logged path
    inside=float(-side * np.mean(r['lane'][m])),         # m the car sits toward the inside of the bend
    inside_log=float(-side * np.mean(r['lane_log'][m])),
    swing=swing(lat), swing_log=swing(lat_log), jerk=jerk(lat), jerk_log=jerk(lat_log),
    dc_corr=float(np.corrcoef(r['dc_log'][m], r['dc'][m])[0, 1]),
    lat=float(np.mean(np.abs(lat_log[m]))), v=float(np.mean(r['v'][m])),
    shift_max=float(np.abs(r['aim'][m]).max()))                 # m, the most the aim moved the view


# ---------------------------------------------------------------- the bend benchmark
# Bends in lateral_windows.txt, each replayed per configuration (hold, aim) and lane_aim/lane_centering
# tuning. Every run is cached on its own, keyed on the sources that decide the curvature, so adding a
# bend or a tuning reruns only what is new. tests/test_lateral_replay.py gates on the same results.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
WINDOWS = os.path.join(HERE, 'lateral_windows.txt')
LEAD_IN = 5.0            # s of straight between closing the loop and the bend
SOURCES = ('selfdrive/controls/lib/lane_centering.py', 'selfdrive/controls/lib/lane_aim.py', 'selfdrive/controls/lib/drive_helpers.py',
           'selfdrive/modeld/modeld.py', 'tools/tesla_analysis/latsim.py')


def windows(path=WINDOWS):
  """[(segment, loop closes, end, group)]; group is the section header the bend sits under."""
  out, group = [], ''
  for line in open(path):
    if line.startswith('## '):
      group = line[3:].strip()
    elif line.strip() and not line.startswith('#'):
      seg, a, b = line.split()[:3]
      out.append((seg, float(a), float(b), group))
  return out


def _source_hash():
  import hashlib
  h = hashlib.sha256()
  for src in SOURCES:
    h.update(open(os.path.join(ROOT, src), 'rb').read())
  pkl = 'driving_tinygrad.pkl' if MODEL == 'stock' else f'{MODEL}_driving_tinygrad.pkl'
  h.update(f"{os.path.getsize(os.path.join(S, pkl))} {ACT_DELAY} {ACT_TAU} {LEAD_IN} {MODEL}".encode())
  return h.hexdigest()[:12]


def _run_key(src, seg, close, end, cfg, tune):
  t = ','.join(f'{k}={v}' for k, v in sorted((tune or {}).items())) or 'shipped'
  return os.path.join(S, 'cache', 'runs', src, f'{seg}_{close:g}_{end:g}_h{int(cfg[0])}a{int(cfg[1])}_{t}.pkl')


def _bench_job(job):
  import pickle
  from openpilot.selfdrive.controls.lib import lane_centering, lane_aim
  seg, close, end, cfg, tune, key = job
  for mod in (lane_centering, lane_aim):          # a worker runs many jobs: start each from the shipped constants
    if not hasattr(mod, '_shipped'):
      mod._shipped = {k: getattr(mod, k) for k in dir(mod) if k.isupper()}
    for k, v in mod._shipped.items():
      setattr(mod, k, v)
  r = run(seg, hold=cfg[0], aim=cfg[1], closed=True, tclose=close, t0=max(0.0, close - 3.0), t1=end, tune=tune)
  st = load(seg)[2]
  out = (metrics(r, close + LEAD_IN), (bool(st['hold_driven']), bool(st['aim_driven'])))
  os.makedirs(os.path.dirname(key), exist_ok=True)
  pickle.dump(out, open(key, 'wb'))
  return out


def bench(cfgs, tune=None, wins=None, procs=None):
  """({(segment, cfg): metrics}, {segment: whether the drive had the hold}) for every bend and cfg."""
  import pickle
  from multiprocessing import get_context
  wins = windows() if wins is None else wins
  src = _source_hash()
  jobs = [(seg, a, b, cfg, tune, _run_key(src, seg, a, b, cfg, tune)) for seg, a, b, _ in wins for cfg in cfgs]
  todo = [j for j in jobs if not os.path.isfile(j[-1])]
  if todo:
    with get_context('spawn').Pool(procs or min(os.cpu_count() or 1, len(todo))) as pool:
      pool.map(_bench_job, todo, chunksize=1)
  runs, driven = {}, {}
  for seg, a, b, cfg, _, key in jobs:
    runs[(seg, cfg)], driven[seg] = pickle.load(open(key, 'rb'))
  return runs, driven


def table(runs, wins, base=(False, False), cfg=(False, True)) -> str:
  rows = [f"{'bend':28s} {'lat':>5s} {'v':>4s} {'inside':>14s} {'swing':>6s} {'jerk':>6s} {'shift':>5s}"]
  sums = {}
  for seg, _, _, group in wins:
    o, a = runs[(seg, base)], runs[(seg, cfg)]
    sw, jk = a['swing'] / o['swing'], a['jerk'] / o['jerk']
    for k, v in (('inside_o', o['inside']), ('inside_a', a['inside']), ('so', o['swing']), ('sa', a['swing']), ('jo', o['jerk']), ('ja', a['jerk'])):
      sums.setdefault(group, {}).setdefault(k, []).append(v)
    rows.append(f"{seg:28s} {o['lat']:5.2f} {o['v'] * 3.6:4.0f} {o['inside']:+.2f} -> {a['inside']:+.2f}  x{sw:.2f}  x{jk:.2f}  {a.get('shift_max', float('nan')):.2f}")
  for group, s in sums.items():
    rows.append(f"  {group or 'all':26s} inside {np.mean(s['inside_o']):+.3f} -> {np.mean(s['inside_a']):+.3f}   swing x{np.mean(s['sa']) / np.mean(s['so']):.3f}"
                f"   jerk x{np.mean(s['ja']) / np.mean(s['jo']):.3f}   worst jerk x{max(np.array(s['ja']) / np.array(s['jo'])):.2f}")
  return '\n'.join(rows)


def main():
  if sys.argv[1] == 'bench':
    # latsim.py bench [AIM_MAX=0.2 ...]: every bend without the aim and with it (tuned as given)
    tune = {k: float(v) for k, v in (a.split('=') for a in sys.argv[2:])} or None
    wins = windows()
    off, _ = bench([(False, False)], wins=wins)
    aim, _ = bench([(False, True)], tune=tune, wins=wins)
    print(table({**off, **aim}, wins))
    return
  seg = sys.argv[1]
  kw = dict(a.split('=') for a in sys.argv[2:])
  r = run(seg, hold=(kw['HOLD'] == '1') if 'HOLD' in kw else None, closed=kw.get('CLOSED', '0') == '1',
          tclose=float(kw.get('TCLOSE', 0)), t0=float(kw.get('T0', 0)), t1=float(kw.get('T1', 60)),
          einit=float(kw.get('EINIT', 0)), e0=float(kw.get('E0', 0)), psi0=float(kw.get('PSI0', 0)))
  if 'OUT' in kw: np.savez(kw['OUT'], **r)
  r['closed'][:] = 1
  for k, v in metrics(r).items(): print(f'{k:11s} {v:+.3f}')


if __name__ == '__main__':
  main()
