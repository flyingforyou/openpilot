#!/usr/bin/env python3
from functools import cached_property, partial
import os
os.environ['GMMU'] = '0' # for usbgpu fast loading, noop for qcom
from tinygrad.tensor import Tensor
from tinygrad.device import Device
import struct
import threading
import time
import numpy as np
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.cereal.messaging import PubMaster, SubMaster
from openpilot.cereal.services import SERVICE_LIST
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient, VisionBuf
from opendbc.car.car_helpers import get_demo_car_params
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import config_realtime_process, DT_MDL
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.overtake_block import OvertakeBlock
from openpilot.selfdrive.controls.lib.lane_aim import LaneAim, aim_allowed, shifted_warp, DEFAULT_HEIGHT, to_road_frame, lat_accel_ahead
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, should_stop, smooth_value, get_curvature_from_plan, \
                                                           get_lat_smooth_seconds_dynamic
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.selfdrive.modeld.compile_modeld import (make_input_queues, make_split_input_queues, make_stateful_input_queues,
                                                       WARP_INPUTS, LEGACY_WARP_INPUTS, POLICY_INPUTS)
from openpilot.selfdrive.modeld.fill_model_msg import fill_model_msg, fill_driving_model_data, fill_pose_msg, PublishState
from openpilot.common.file_chunker import open_file_chunked
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.helpers import usbgpu_present, usbgpu_compiled, modeld_pkl_path, get_tg_input_devices, load_oob
from openpilot.selfdrive.modeld.model_manager import STOCK_MODEL_ID, load_external_artifact, resolve_selected

PROCESS_NAME = "openpilot.selfdrive.modeld.modeld"
SEND_RAW_PRED = os.getenv('SEND_RAW_PRED')

LAT_SMOOTH_SECONDS = 0.0
LONG_SMOOTH_SECONDS = 0.3
MIN_LAT_CONTROL_SPEED = 0.3
BIG_MODEL_TIMEOUT = 60

# Optional lateral smoothing, off unless LatSmoothSec is set. Ported from CarrotPilot, which turns
# on the same low-pass upstream already runs on the longitudinal side (LONG_SMOOTH_SECONDS) and
# leaves at 0.0 for lateral, and adds an extra term for when the model is unsure of the path.
#
# Why it is wanted here: the model emits curvature*v^2 and modeld divides by v^2 (see
# get_action_from_model), so the same action noise becomes 1/v^2 more curvature noise as the car
# slows. Measured over two drives, the per-sample curvature jitter at 3-7 km/h is 13-17x the
# highway figure, and coming to a stop behind a lead the command asked for up to 1341 deg/s of
# steering against a 250 deg/s rate limit -- which is the wheel shaking at ~2 Hz, worst (4.8 deg
# peak-to-peak) between 1 and 3 m/s. A low-pass is the right tool because it leaves the
# steady-state curvature alone, so low-speed turn authority is untouched; only the jitter goes.
#
# The extra term keys off the model's own 1s lateral position uncertainty. Carrot's version reads
# it as plan_stds[0, 10, Plan.POSITION, 1] -- four indices into a 3-D (batch, IDX_N, PLAN_WIDTH)
# array, so it raises IndexError, gets swallowed by its try/except, and the extra is silently
# always 0. Indexed correctly here: POSITION is x,y,z at 0,1,2, so y is feature 1.
# The helper itself lives in drive_helpers next to smooth_value, whose tau it computes, so it can
# be unit tested without pulling in the model runtime.

# The built-in artifact declares no model_type; the ones that do say which of the two layouts
# they use. A split artifact runs vision and one or more policies as separate graphs and
# publishes a metadata block per graph, so its outputs arrive as several tensors.
BUILTIN_MODEL_TYPE = 'supercombo'
SPLIT_MODEL_TYPES = ('vision_policy', 'vision_multi_policy')
SUPPORTED_MODEL_TYPES = (BUILTIN_MODEL_TYPE,) + SPLIT_MODEL_TYPES
SUPPORTED_ARTIFACT_FORMAT = 1
# Inputs modeld owns rather than reads off the artifact's declaration.
DERIVED_NPY_INPUTS = ('desire', 'prev_feat', 'tfm', 'big_tfm')
# Everything else an artifact may ask for. A policy wanting something not on this list is one
# modeld cannot feed, which has to be a load failure rather than a KeyError mid-drive.
SUPPLIED_NPY_INPUTS = ('traffic_convention', 'action_t', 'prev_action')


def get_action_from_model(model_output: dict[str, np.ndarray], prev_action: log.ModelDataV2.Action,
                          lat_action_t: float, long_action_t: float, v_ego: float,
                          lat_smooth_seconds: float = LAT_SMOOTH_SECONDS) -> log.ModelDataV2.Action:
  if 'action' not in model_output:
    plan = model_output['plan'][0]
    desired_accel = get_accel_from_plan(plan[:,Plan.VELOCITY][:,0],
                                        plan[:,Plan.ACCELERATION][:,0],
                                        ModelConstants.T_IDXS,
                                        action_t=long_action_t)
    desired_curvature = get_curvature_from_plan(plan[:,Plan.T_FROM_CURRENT_EULER][:,2],
                                                plan[:,Plan.ORIENTATION_RATE][:,2],
                                                ModelConstants.T_IDXS,
                                                v_ego,
                                                lat_action_t)
  else:
    desired_accel = model_output['action'][0,1]
    desired_curvature = model_output['action'][0,0] / (max(2.5, v_ego))**2
  stop = should_stop(v_ego, desired_accel)
  desired_accel = smooth_value(desired_accel, prev_action.desiredAcceleration, LONG_SMOOTH_SECONDS)
  if v_ego > MIN_LAT_CONTROL_SPEED:
    desired_curvature = smooth_value(desired_curvature, prev_action.desiredCurvature, lat_smooth_seconds)
  else:
    desired_curvature = prev_action.desiredCurvature

  return log.ModelDataV2.Action(desiredCurvature=float(desired_curvature),
                                desiredAcceleration=float(desired_accel),
                                shouldStop=bool(stop))


def side_evidence(model_v2, radar_state, car_state):
  """(outer_line_prob, road_edge_distance), nearest lead for the side the blinker points at.

  Returns (None, None) when no single blinker is on, which is also what the gates read as
  "nothing to say" -- there is no side to judge until the driver has picked one.
  """
  left, right = bool(car_state.leftBlinker), bool(car_state.rightBlinker)
  if left == right:
    return None, None
  try:
    probs = model_v2.laneLineProbs
    edges = model_v2.roadEdges
    if len(probs) < 4 or len(edges) < 2:
      return None, None
    if left:
      # y is right-positive, so the left edge sits at negative y and its distance is the negation
      lane_side = (float(probs[0]), -float(edges[0].y[0]))
    else:
      lane_side = (float(probs[3]), float(edges[1].y[0]))
  except (AttributeError, IndexError, TypeError, ValueError):
    lane_side = None
  side_lead = radar_state.leadLeft if left else radar_state.leadRight
  return lane_side, side_lead


class ChestnutState:
  # only modeld can access chestnut
  def __init__(self, pm: PubMaster, big: bool):
    self.pm = pm
    self.big = big
    self.valid = True
    self.sends = 0
    self.metrics = {}

  @cached_property
  def power_limit(self) -> int:
    smu = Device["AMD"].iface.dev_impl.smu
    return smu._send_msg(smu.smu_mod.PPSMC_MSG_GetPptLimit, 0, read_back_arg=True, timeout=100)

  def send(self) -> None:
    msg = messaging.new_message('chestnutState')
    state = msg.chestnutState
    self.sends += 1
    if self.big and "AMD" in Device._opened_devices and self.sends % 100 == 1:
      try:
        smu = Device["AMD"].iface.dev_impl.smu
        smu._send_msg(smu.smu_mod.PPSMC_MSG_TransferTableSmu2Dram, smu.smu_mod.TABLE_SMU_METRICS, timeout=100)
        metrics = smu.read_table(smu.smu_mod.SmuMetricsExternal_t, smu.smu_mod.TABLE_SMU_METRICS).SmuMetrics
        self.metrics = {'tempC': metrics.AvgTemperature[smu.smu_mod.TEMP_HOTSPOT],
                        'memoryTempC': metrics.AvgTemperature[smu.smu_mod.TEMP_MEM],
                        'powerDrawW': metrics.AverageSocketPower,
                        'powerLimitW': self.power_limit,
                        'gpuUsagePercent': metrics.AverageGfxActivity,
                        'gpuClockMhz': metrics.AverageGfxclkFrequencyPostDs,
                        'fanSpeedRpm': metrics.AvgFanRpm}
        self.valid = True
      except Exception:
        if self.valid:
          cloudlog.exception("chestnut state read failed")
        self.valid = False
        self.metrics.clear()
    if self.big:
      for k, v in self.metrics.items():
        setattr(state, k, v)

    asm_valid = False
    if "AMD" in Device._opened_devices:
      try:
        # ASM runs on USB-C power, these still read without a gpu
        asm = Device["AMD"].iface.pci_dev.usb
        state.pcieLtssm = asm.read(0xB450, 1)[0]
        state.supplyVoltage, state.supplyCurrent = struct.unpack('<Hh', bytes(asm.usb.control_read(0xC0, 5))[:4])
        asm_valid = True
      except Exception:
        pass

    msg.valid = asm_valid and (not self.big or self.valid)
    self.pm.send('chestnutState', msg)


class FrameMeta:
  frame_id: int = 0
  timestamp_sof: int = 0
  timestamp_eof: int = 0

  def __init__(self, vipc=None):
    if vipc is not None:
      self.frame_id, self.timestamp_sof, self.timestamp_eof = vipc.frame_id, vipc.timestamp_sof, vipc.timestamp_eof


class ModelState:
  prev_desire: np.ndarray  # for tracking the rising edge of the pulse

  def __init__(self, cam_w: int, cam_h: int, usbgpu: bool, model_id: str = STOCK_MODEL_ID):
    input_devices = get_tg_input_devices(PROCESS_NAME, usbgpu)
    self.WARP_DEV, self.QUEUE_DEV = input_devices['WARP_DEV'], input_devices['QUEUE_DEV']
    self.model_id = model_id
    self.external = model_id != STOCK_MODEL_ID
    if self.external:
      # A downloaded artifact is a plain pickle in a directory outside the tree. The built-in
      # one keeps the path it has always had, including the big/USB GPU variant.
      jits = load_external_artifact(model_id)
      if jits.get('format_version') != SUPPORTED_ARTIFACT_FORMAT:
        raise ValueError(f"unsupported artifact format {jits.get('format_version')!r}")
    else:
      jits = load_oob(open_file_chunked(modeld_pkl_path(usbgpu)))
    self.metadata = metadata = jits['metadata']

    # Which layout this is comes from the artifact, never from which model was picked.
    self.model_type = jits.get('model_type', BUILTIN_MODEL_TYPE)
    if self.model_type not in SUPPORTED_MODEL_TYPES:
      raise ValueError(f"unsupported model_type {self.model_type!r}")
    self.split = self.model_type in SPLIT_MODEL_TYPES
    self.stateful = bool(jits.get('stateful')) and not self.split

    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.usbgpu = usbgpu

    self.frame_skip = int(jits.get('frame_skip', ModelConstants.MODEL_RUN_FREQ // ModelConstants.MODEL_CONTEXT_FREQ))
    self.policy_input_keys = tuple(jits.get('policy_input_keys', POLICY_INPUTS))
    # Who owns the image history: a policy that takes the raw image queues samples them itself
    # and the warp just returns warped frames; one that does not gets its images already
    # sampled by the warp. Artifacts that state it are believed, and the ones that do not are
    # read off the queues their policy asks for, which says the same thing.
    pipeline = jits.get('image_history_pipeline')
    self.image_history_in_policy = (pipeline == 'policy') if pipeline is not None \
      else ('img_q' in self.policy_input_keys)
    self.warp_input_keys = tuple(jits.get('warp_input_keys',
                                          WARP_INPUTS if self.image_history_in_policy else LEGACY_WARP_INPUTS))

    if self.split:
      self.policy_order = list(jits['policy_order'])
      # The policy that decides how the car moves. Every policy in the artifact takes the same
      # inputs, so the queues are sized from this one.
      self.primary_policy = 'on_policy' if 'on_policy' in self.policy_order else self.policy_order[0]
      vision_shapes = metadata['vision']['input_shapes']
      policy_shapes = metadata[self.primary_policy]['input_shapes']
      self.input_shapes = {**vision_shapes, **policy_shapes}
      self.output_slices: dict[str, slice] = {}
      self._make_queues = partial(make_split_input_queues, vision_shapes, policy_shapes, self.frame_skip)
    else:
      self.policy_order, self.primary_policy = [], None
      # An external supercombo artifact nests its single metadata block under 'model'; the
      # built-in one has always published it flat.
      model_meta = metadata.get('model', metadata)
      self.input_shapes = model_meta['input_shapes']
      self.output_slices = model_meta['output_slices']
      # A stateful model (upstream's Cheddar line) takes only the current frame and hands its
      # image, feature and desire history back as next_* outputs; the compiled policy writes
      # them back into its own state queues, so modeld just keeps those queues alive.
      if self.stateful:
        self._make_queues = partial(make_stateful_input_queues, self.input_shapes, model_meta['state_dtypes'])
      else:
        self._make_queues = partial(make_input_queues, self.input_shapes, self.frame_skip)

    # The camera streams the model is fed from. A stateful model's inputs are new_img and its
    # state_img_q, neither of which is a camera, so it uses the same two streams as the rest.
    self.vision_input_names = ['img', 'big_img'] if self.stateful \
      else [k for k in self.input_shapes if 'img' in k]
    self.input_queues, self.npy = self._make_queues(device=self.QUEUE_DEV)
    # A combined graph hands its feature vector back for modeld to re-feed; a split one keeps
    # the history inside its own graph and has nowhere to put it.
    self.feeds_back_features = 'prev_feat' in self.npy and 'hidden_state' in self.output_slices
    if self.external:
      unknown = [k for k in self.npy if k not in DERIVED_NPY_INPUTS + SUPPLIED_NPY_INPUTS]
      if unknown:
        raise ValueError(f"artifact asks for inputs modeld cannot supply: {unknown}")
    self.full_frames: dict[str, Tensor] = {}
    self._blob_cache: dict[tuple[str, int], Tensor] = {}
    self.parser = Parser()
    # Each section of a split artifact carries only some of the fields, so its parser has to
    # accept the ones that are somewhere else.
    self.split_parser = Parser(ignore_missing=True)
    self.frame_buf_params = {k: get_nv12_info(cam_w, cam_h) for k in ('img', 'big_img')}
    self.run_policy = jits['run_policy']
    self.warp = jits[(cam_w,cam_h)]

  def slice_outputs(self, model_outputs: np.ndarray, output_slices: dict[str, slice]) -> dict[str, np.ndarray]:
    parsed_model_outputs = {k: model_outputs[np.newaxis, v] for k,v in output_slices.items()}
    return parsed_model_outputs

  def parse_split_outputs(self, outputs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Vision first, then one tensor per entry in policy_order."""
    vision_output, *policy_outputs = outputs
    parsed = self.split_parser.parse_split_outputs(
      self.slice_outputs(vision_output, self.metadata['vision']['output_slices']))
    results = {k: self.split_parser.parse_split_outputs(self.slice_outputs(o, self.metadata[k]['output_slices']))
               for k, o in zip(self.policy_order, policy_outputs, strict=True)}
    # The primary policy is applied last so it wins wherever two policies name the same field.
    for k in self.policy_order:
      if k != self.primary_policy:
        parsed.update(results[k])
    parsed.update(results[self.primary_policy])
    return parsed

  def run(self, bufs: dict[str, VisionBuf], transforms: dict[str, np.ndarray],
          inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    for key in bufs.keys():
      ptr = np.frombuffer(bufs[key].data, dtype=np.uint8).ctypes.data
      yuv_size = self.frame_buf_params[key][3]
      # There is a ringbuffer of imgs, just cache tensors pointing to all of them
      cache_key = (key, ptr)
      if cache_key not in self._blob_cache:
        self._blob_cache[cache_key] = Tensor.from_blob(ptr, (yuv_size,), dtype='uint8', device=self.WARP_DEV)
      self.full_frames[key] = self._blob_cache[cache_key]

    # Model decides when action is completed, so desire input is just a pulse triggered on rising edge
    inputs['desire_pulse'][0] = 0
    self.npy['desire'][:] = np.where(inputs['desire_pulse'] - self.prev_desire > .99, inputs['desire_pulse'], 0)
    self.prev_desire[:] = inputs['desire_pulse']
    # traffic_convention and action_t on every model so far, and whatever else an artifact
    # declared -- prev_action only for a policy that actually asks for it.
    for k, buf in self.npy.items():
      if k not in DERIVED_NPY_INPUTS:
        buf[:] = inputs[k]
    self.npy['tfm'][:,:] = transforms['img'][:,:]
    self.npy['big_tfm'][:,:] = transforms['big_img'][:,:]

    warp_out = self.warp(**{k: self.input_queues[k] for k in self.warp_input_keys},
                         frame=self.full_frames['img'], big_frame=self.full_frames['big_img'])

    policy_queues = {k: self.input_queues[k] for k in self.policy_input_keys if k in self.input_queues}
    if self.image_history_in_policy:
      outs = self.run_policy(**policy_queues, warped=warp_out)
    else:
      img, big_img = warp_out
      outs = self.run_policy(**policy_queues, img=img, big_img=big_img)

    if self.split:
      outputs = [o.numpy().flatten() for o in outs]
      if not all(np.all(np.isfinite(o)) for o in outputs):
        cloudlog.error("model output not finite, dropping frame")
        return None
      outputs_dict = self.parse_split_outputs(outputs)
      if SEND_RAW_PRED:
        outputs_dict['raw_pred'] = np.concatenate(outputs)
      return outputs_dict

    out, = outs
    model_output = out.numpy()[0]
    if (self.usbgpu or self.external) and not np.all(np.isfinite(model_output)):
      # TODO remove with prev_feat
      cloudlog.error("model output not finite, dropping frame")
      return None
    outputs_dict = self.parser.parse_outputs(self.slice_outputs(model_output, self.output_slices))
    if self.external:
      # A combined artifact may also predict the action directly. A no-op for one that does
      # not -- the built-in model never comes through here.
      self.split_parser.parse_action_outputs(outputs_dict)
    if self.feeds_back_features:
      self.npy['prev_feat'][:] = model_output[self.output_slices['hidden_state']]

    if SEND_RAW_PRED:
      outputs_dict['raw_pred'] = model_output.copy()
    return outputs_dict

  def warmup(self) -> None:
    dummy_frames = {k: np.zeros(self.frame_buf_params[k][3], dtype=np.uint8) for k in self.vision_input_names}
    eye = np.eye(3, dtype=np.float32)
    dims: dict[str, tuple[int, ...] | int] = {'desire_pulse': ModelConstants.DESIRE_LEN}
    dims.update({k: v.shape for k, v in self.npy.items() if k not in DERIVED_NPY_INPUTS})
    out = self.run(dummy_frames, dict.fromkeys(self.vision_input_names, eye),
                   {k: np.zeros(v, dtype=np.float32) for k, v in dims.items()})
    # Warmup is also where an external artifact gets checked: an inference that produces
    # nothing usable, or output the controller cannot act on, has to fail the load here rather
    # than mid-drive. The built-in model does not go through this path.
    if self.external:
      if out is None:
        raise RuntimeError("no usable output from warmup inference")
      if 'action' not in out and 'plan' not in out:
        raise RuntimeError(f"model output has neither 'action' nor 'plan': {sorted(out)}")
    self.input_queues, self.npy = self._make_queues(device=self.QUEUE_DEV)
    self.prev_desire[:] = 0
    self.full_frames.clear()
    self._blob_cache.clear()


def main(demo=False):
  cloudlog.warning("modeld init")

  USBGPU = usbgpu_present() and usbgpu_compiled()
  if USBGPU:
    os.environ['HCQDEV_WAIT_TIMEOUT_MS'] = '3000'
  params = Params()
  params.put_bool("UsbGpuLoading", USBGPU)
  params.remove("UsbGpuActive")

  config_realtime_process(7, 54)

  # visionipc clients
  while True:
    available_streams = VisionIpcClient.available_streams("camerad", block=False)
    if available_streams:
      use_extra_client = VisionStreamType.VISION_STREAM_WIDE_ROAD in available_streams and VisionStreamType.VISION_STREAM_NARROW_ROAD in available_streams
      main_wide_camera = VisionStreamType.VISION_STREAM_NARROW_ROAD not in available_streams
      break
    time.sleep(.1)

  vipc_client_main_stream = VisionStreamType.VISION_STREAM_WIDE_ROAD if main_wide_camera else VisionStreamType.VISION_STREAM_NARROW_ROAD
  vipc_client_main = VisionIpcClient("camerad", vipc_client_main_stream, True)
  vipc_client_extra = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, False)
  cloudlog.warning(f"vision stream set up, main_wide_camera: {main_wide_camera}, use_extra_client: {use_extra_client}")

  while not vipc_client_main.connect(False):
    time.sleep(0.1)
  while use_extra_client and not vipc_client_extra.connect(False):
    time.sleep(0.1)

  cloudlog.warning(f"connected main cam with buffer size: {vipc_client_main.buffer_len} ({vipc_client_main.width} x {vipc_client_main.height})")
  if use_extra_client:
    cloudlog.warning(f"connected extra cam with buffer size: {vipc_client_extra.buffer_len} ({vipc_client_extra.width} x {vipc_client_extra.height})")

  st = time.monotonic()
  cloudlog.warning("loading model")
  model = None
  if USBGPU:
    big_model = None
    def load_big():
      nonlocal big_model
      try:
        m = ModelState(vipc_client_main.width, vipc_client_main.height, True)
        m.warmup()
        big_model = m
      except Exception:
        cloudlog.exception("big model load failed")
    loader = threading.Thread(target=load_big, daemon=True)
    loader.start()
    loader.join(BIG_MODEL_TIMEOUT)
    model = big_model
    params.put_bool("UsbGpuActive", model is not None)

  # The selection only ever applies to the small model that runs on the device's own compute.
  # The big/USB GPU path above is untouched by it and always loads the built-in big artifact.
  small_model = None
  if model is None or USBGPU:
    selected_model = resolve_selected(params)
    if selected_model != STOCK_MODEL_ID:
      try:
        small_model = ModelState(vipc_client_main.width, vipc_client_main.height, False, model_id=selected_model)
        small_model.warmup()
      except Exception as e:
        small_model = None
        cloudlog.exception(f"External driving model {selected_model} failed to load: {e}")
        cloudlog.error("Falling back to stock driving model")
    if small_model is None:
      small_model = ModelState(vipc_client_main.width, vipc_client_main.height, False)
  if model is None:
    model = small_model
  params.put_bool("UsbGpuLoading", False)
  # What is actually running, as opposed to what was asked for. Written only once the model is
  # loaded and, for an external one, has produced an output. Reporting it must never be what
  # stops the car from driving, hence the guard.
  try:
    params.put("RunningDrivingModel", model.model_id)
  except Exception:
    cloudlog.exception("could not report the running driving model")
  cloudlog.warning(f"models loaded in {time.monotonic() - st:.1f}s, modeld starting on {model.model_id}")

  # messaging
  pub_socks = ["modelV2", "drivingModelData", "cameraOdometry"] + (["chestnutState"] if USBGPU else [])
  pm = PubMaster(pub_socks)
  # radarState is here only for the lane change gate's adjacent-lane leads. sm.update(0) is
  # non-blocking, so a service that never appears costs nothing but an empty message.
  sm = SubMaster(["deviceState", "carState", "narrowRoadCameraState", "extrinsicsCalibration", "driverMonitoringState", "carControl",
                  "controlsState", "lateralDelay", "radarState"])

  publish_state = PublishState()
  params = Params()
  chestnut_state = ChestnutState(pm, model.usbgpu) if USBGPU else None

  # setup filter to track dropped frames
  frame_dropped_filter = FirstOrderFilter(0., 10., 1. / ModelConstants.MODEL_RUN_FREQ)
  frame_id = 0
  last_vipc_frame_id = 0
  run_count = 0

  model_transform_main = np.zeros((3, 3), dtype=np.float32)
  model_transform_extra = np.zeros((3, 3), dtype=np.float32)
  extrinsics_calibration_seen = False
  buf_main, buf_extra = None, None
  meta_main = FrameMeta()
  meta_extra = FrameMeta()

  if demo:
    CP = get_demo_car_params()
  else:
    CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  cloudlog.info("modeld got CarParams: %s", CP.brand)

  # TODO this needs more thought, use .2s extra for now to estimate other delays
  # TODO Move smooth seconds to action function
  long_delay = CP.longitudinalActuatorDelay + LONG_SMOOTH_SECONDS
  prev_action = log.ModelDataV2.Action()

  DH = DesireHelper()
  OB = OvertakeBlock()
  # Where the model aims in a bend (LaneCenteringAim): see lane_aim.py. The shift it holds is what
  # the next frame is warped with.
  LA = LaneAim()
  # Tuned on the stock model only; another model running here never gets the shift (lane_aim.AIM_MODELS).
  aim_model_ok = aim_allowed(model.model_id)
  if not aim_model_ok:
    cloudlog.warning(f"lane aim: off for driving model {model.model_id}")
  def read_aim_enabled() -> bool:
    if not aim_model_ok:
      return False
    # an unreadable key must leave the feature off, not stop the model
    try:
      return bool(params.get_bool("LaneCenteringAim"))
    except Exception:
      return False
  aim_enabled = read_aim_enabled()
  aim_calib = None    # (device_from_calib_euler, main intrinsics, extra intrinsics, camera height)

  # Optional lateral smoothing (LatSmoothSec, centiseconds; 0 = off). Re-read periodically so it
  # can be turned on mid-drive from /live. lat_smooth_dynamic is what actually got applied on the
  # previous frame, and it feeds lat_delay so the model is asked to look far enough ahead to pay
  # for the filter's own lag -- the same compensation upstream does with the LAT_SMOOTH_SECONDS
  # constant, just following a value that moves.
  # Plain Params has no get_float/get_int (that is carrot's TypedParams wrapper); get() already
  # returns an int for an INT key. A silent except here is what left carrot's own version of this
  # feature quietly doing nothing, so say so once rather than just falling back to off.
  model_frame = 0
  lat_smooth_seconds = LAT_SMOOTH_SECONDS
  lat_smooth_dynamic = LAT_SMOOTH_SECONDS
  lat_smooth_read_failed = False

  while True:
    model_frame += 1
    if model_frame % 100 == 0:
      aim_enabled = read_aim_enabled()
      try:
        lat_smooth_seconds = (params.get("LatSmoothSec") or 0) * 0.01
      except Exception:
        lat_smooth_seconds = LAT_SMOOTH_SECONDS
        if not lat_smooth_read_failed:
          lat_smooth_read_failed = True
          cloudlog.exception("LatSmoothSec unreadable, lateral smoothing stays off")
    # Keep receiving frames until we are at least 1 frame ahead of previous extra frame
    while meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
      buf_main = vipc_client_main.recv()
      meta_main = FrameMeta(vipc_client_main)
      if buf_main is None:
        break

    if buf_main is None:
      cloudlog.debug("vipc_client_main no frame")
      continue

    if use_extra_client:
      # Keep receiving extra frames until frame id matches main camera
      while True:
        buf_extra = vipc_client_extra.recv()
        meta_extra = FrameMeta(vipc_client_extra)
        if buf_extra is None or meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
          break

      if buf_extra is None:
        cloudlog.debug("vipc_client_extra no frame")
        continue

      if abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) > 10000000:
        cloudlog.error(f"frames out of sync! main: {meta_main.frame_id} ({meta_main.timestamp_sof / 1e9:.5f}),\
                         extra: {meta_extra.frame_id} ({meta_extra.timestamp_sof / 1e9:.5f})")

    else:
      # Use single camera
      buf_extra = buf_main
      meta_extra = meta_main

    sm.update(0)
    desire = DH.desire
    is_rhd = sm["driverMonitoringState"].isRHD
    frame_id = sm["narrowRoadCameraState"].frameId
    v_ego = max(sm["carState"].vEgo, 0.)
    lat_delay = sm["lateralDelay"].lateralDelay + lat_smooth_dynamic
    if sm.updated["extrinsicsCalibration"] and sm.seen['narrowRoadCameraState'] and sm.seen['deviceState']:
      device_from_calib_euler = np.array(sm["extrinsicsCalibration"].rpyCalib, dtype=np.float32)
      dc = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['narrowRoadCameraState'].sensor))]
      main_intrinsics = dc.wide_road.intrinsics if main_wide_camera else dc.narrow_road.intrinsics
      model_transform_main = get_warp_matrix(device_from_calib_euler, main_intrinsics, False).astype(np.float32)
      has_wide_camera = use_extra_client or main_wide_camera
      extra_intrinsics = dc.wide_road.intrinsics if has_wide_camera else dc.narrow_road.intrinsics
      model_transform_extra = get_warp_matrix(device_from_calib_euler, extra_intrinsics, True).astype(np.float32)
      extrinsics_calibration_seen = True
      cal_height = sm["extrinsicsCalibration"].height
      aim_calib = (device_from_calib_euler, main_intrinsics, extra_intrinsics,
                   float(cal_height[0]) if len(cal_height) else DEFAULT_HEIGHT)

    traffic_convention = np.zeros(2)
    traffic_convention[int(is_rhd)] = 1

    vec_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    if desire >= 0 and desire < ModelConstants.DESIRE_LEN:
      vec_desire[desire] = 1

    # tracked dropped frames
    vipc_dropped_frames = max(0, meta_main.frame_id - last_vipc_frame_id - 1)
    frames_dropped = frame_dropped_filter.update(min(vipc_dropped_frames, 10))
    if run_count < 10: # let frame drops warm up
      frame_dropped_filter.x = 0.
      frames_dropped = 0.
    run_count = run_count + 1

    frame_drop_ratio = frames_dropped / (1 + frames_dropped)

    bufs = {name: buf_extra if 'big' in name else buf_main for name in model.vision_input_names}
    transforms = {name: model_transform_extra if 'big' in name else model_transform_main for name in model.vision_input_names}
    aim_shift = LA.shift if aim_calib is not None else 0.0
    if aim_shift != 0.0:
      transforms = {name: shifted_warp(aim_calib[0], aim_calib[2] if 'big' in name else aim_calib[1], 'big' in name,
                                       aim_shift, aim_calib[3]).astype(np.float32) for name in model.vision_input_names}
    frame_delay = DT_MDL # compensate for time passed since the frame was captured: current_time - timestamp_eof is 50ms on average
    action_delay = DT_MDL / 2 # middle of the interval between model output (current state) and next frame (expected state)
    lat_action_t = lat_delay + frame_delay + action_delay
    long_action_t = long_delay + frame_delay + action_delay
    inputs: dict[str, np.ndarray] = {
      'desire_pulse': vec_desire,
      'traffic_convention': traffic_convention,
      'action_t': np.array([lat_action_t, long_action_t], dtype=np.float32),
    }
    # Only for a policy whose artifact declares it as an input -- most do not.
    if 'prev_action' in model.npy:
      inputs['prev_action'] = np.array([prev_action.desiredCurvature * max(2.5, v_ego) ** 2,  # same floor as the action's division
                                        prev_action.desiredAcceleration], dtype=np.float32)

    mt1 = time.perf_counter()
    try:
      model_output = model.run(bufs, transforms, inputs)
    except Exception:
      if not params.get_bool("UsbGpuActive"):
        raise
      # fallback to small model
      cloudlog.exception("big model failed, fall back to small")
      params.put_bool("UsbGpuActive", False)
      model = small_model
      if chestnut_state is not None:
        chestnut_state.big = False
      run_count = 0
      model_output = None
    mt2 = time.perf_counter()
    model_execution_time = mt2 - mt1

    if model_output is not None:
      modelv2_send = messaging.new_message('modelV2')
      drivingdata_send = messaging.new_message('drivingModelData')
      posenet_send = messaging.new_message('cameraOdometry')

      lat_smooth_dynamic, _smooth_driver = get_lat_smooth_seconds_dynamic(model_output, lat_smooth_seconds)
      # Upstream #39091: while lateral is off, seed the smoothed curvature from what the car is
      # actually doing, so the first command after engaging starts at the wheel instead of at
      # wherever the smoothing drifted to.
      if not sm['carControl'].latActive:
        prev_action.desiredCurvature = sm['controlsState'].curvature
      action = get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego,
                                     lat_smooth_dynamic)
      prev_action = action
      fill_model_msg(modelv2_send, model_output, action,
                     publish_state, meta_main.frame_id, meta_extra.frame_id, frame_id,
                     frame_drop_ratio, meta_main.timestamp_eof, model_execution_time, extrinsics_calibration_seen)
      modelv2_send.modelV2.big = model.usbgpu
      # Lines, edges and leads were seen through aim_shift: report them where they are on the road,
      # before anything here or downstream (radard, LDW, the UI, the lane change gates) reads them.
      try:
        to_road_frame(modelv2_send.modelV2, aim_shift)
      except Exception:
        cloudlog.exception("lane aim: outputs left as the model saw them")

      desire_state = modelv2_send.modelV2.meta.desireState
      l_lane_change_prob = desire_state[log.Desire.laneChangeLeft]
      r_lane_change_prob = desire_state[log.Desire.laneChangeRight]
      lane_change_prob = l_lane_change_prob + r_lane_change_prob
      # What the car can see about the side the blinker points at. Looked up here because this
      # is where left and right are already known; DesireHelper only learns the direction from
      # the blinker it is handed.
      lane_side, side_lead = side_evidence(modelv2_send.modelV2, sm['radarState'], sm['carState'])
      # A vehicle we have just passed, which the camera has lost and the blind spot has not yet
      # found. Fed here because this is where carState is already in hand each frame.
      now = time.monotonic()
      OB.update(sm['carState'].dasObjects, now, sm['carState'].vEgo)
      overtake_hold = OB.blocked(now)
      DH.update(sm['carState'], sm['carControl'].latActive, lane_change_prob, lane_side, side_lead,
                overtake_hold)
      modelv2_send.modelV2.meta.laneChangeState = DH.lane_change_state
      modelv2_send.modelV2.meta.laneChangeDirection = DH.lane_change_direction
      modelv2_send.modelV2.meta.overtakeHoldLeft = overtake_hold[0]
      modelv2_send.modelV2.meta.overtakeHoldRight = overtake_hold[1]

      # The shift takes the lines as the model saw them this frame; the next frame gets the update.
      try:
        lane_lines, lane_probs = modelv2_send.modelV2.laneLines, modelv2_send.modelV2.laneLineProbs
        seen = modelv2_send.modelV2.meta.laneAimShift
        LA.update(lane_lines[1].y[0] - seen, lane_lines[2].y[0] - seen, lane_probs[1], lane_probs[2], v_ego, aim_enabled,
                  sm['carControl'].latActive, bool(sm['carState'].leftBlinker or sm['carState'].rightBlinker),
                  DH.lane_change_state != log.LaneChangeState.off, lat_accel_ahead(modelv2_send.modelV2))
      except Exception:
        cloudlog.exception("lane aim update failed, shift dropped")
        LA.reset()

      fill_driving_model_data(drivingdata_send, modelv2_send)
      fill_pose_msg(posenet_send, model_output, meta_main.frame_id, vipc_dropped_frames, meta_main.timestamp_eof, extrinsics_calibration_seen)
      pm.send('modelV2', modelv2_send)
      pm.send('drivingModelData', drivingdata_send)
      pm.send('cameraOdometry', posenet_send)
    last_vipc_frame_id = meta_main.frame_id

    if chestnut_state is not None and run_count % round(ModelConstants.MODEL_RUN_FREQ / SERVICE_LIST['chestnutState'].frequency) == 0:
      chestnut_state.send()


if __name__ == "__main__":
  try:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    args = parser.parse_args()
    main(demo=args.demo)
  except KeyboardInterrupt:
    cloudlog.warning("got SIGINT")
