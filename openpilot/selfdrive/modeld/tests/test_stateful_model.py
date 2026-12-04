"""Stateful driving models (upstream's Cheddar line): current frame in, history carried as state.

The compiled policy has to feed each next_<state> output back into <state> for the next frame,
with this frame's outputs computed from the states as they were before the write. A model fed
zeros every frame runs and looks plausible for the first four frames -- it only reads its history
every fourth -- so the order is pinned here with a toy model rather than left to a drive.
"""
import numpy as np
from tinygrad import Device, Tensor, TinyJit

from openpilot.selfdrive.modeld.compile_modeld import (get_stateful_npy_shapes, is_stateful, make_run_policy_stateful,
                                                       make_stateful_input_queues, state_pairs)

# Crumbly Cheddar's declaration, as make_metadata_dict reads it
CCM = {
  'input_shapes': {'new_img': (2, 6, 128, 256), 'desire': (8,), 'traffic_convention': (1, 2), 'action_t': (1, 2),
                   'state_img_q': (2, 5, 6, 128, 256), 'state_desire_q': (132, 1, 8), 'state_feat_q': (128, 1, 512)},
  'output_shapes': {'outputs': (1, 2580), 'next_state_img_q': (2, 5, 6, 128, 256),
                    'next_state_desire_q': (132, 1, 8), 'next_state_feat_q': (128, 1, 512)},
}
CD210 = {'input_shapes': {'img': (1, 12, 128, 256), 'features_buffer': (1, 24, 512)}, 'output_shapes': {'outputs': (1, 2576)}}


def test_detects_states_and_packs_the_rest_in_declared_order():
  assert is_stateful(CCM) and not is_stateful(CD210)
  states = state_pairs(CCM)
  assert states == ['state_img_q', 'state_desire_q', 'state_feat_q']
  shapes, sizes = get_stateful_npy_shapes(CCM['input_shapes'], states)
  assert list(shapes) == ['desire', 'traffic_convention', 'action_t'] and sizes == [8, 2, 2]


def test_queues_hold_states_in_their_own_dtype():
  dtypes = {'state_img_q': 'uint8', 'state_desire_q': 'float32', 'state_feat_q': 'float32'}
  q, npy = make_stateful_input_queues(CCM['input_shapes'], dtypes, 'CPU')
  assert q['state_img_q'].dtype.name in ('uchar', 'unsigned char', 'uint8') and q['state_img_q'].shape == (2, 5, 6, 128, 256)
  assert set(npy) == {'tfm', 'big_tfm', 'desire', 'traffic_convention', 'action_t'}


def test_outputs_see_the_old_state_and_the_state_moves_on():
  meta = {'input_shapes': {'new_img': (2,), 'desire': (1,), 'state_a': (3,)},
          'output_shapes': {'outputs': (1, 2), 'next_state_a': (3,)}}

  def model(inputs):
    a = inputs['state_a']
    # the output reports the state it was given; the next state counts frames and adds the image
    return {'outputs': a.sum().reshape(1, 1).cat(inputs['desire'].reshape(1, 1), dim=1),
            'next_state_a': a + 1 + inputs['new_img'].float().sum()}

  states = state_pairs(meta)
  q, npy = make_stateful_input_queues(meta['input_shapes'], {'state_a': 'float32'}, Device.DEFAULT)
  run = TinyJit(make_run_policy_stateful(model, meta, states), prune=True)
  seen = []
  for i in range(5):
    npy['desire'][:] = i
    out, = run(state_a=q['state_a'], packed_npy_inputs=q['packed_npy_inputs'], warped=Tensor(np.zeros(2, dtype=np.uint8)).realize())
    seen.append(out.numpy()[0].tolist())
  # frame i is computed from i increments of 1 on three elements, and sees this frame's desire
  assert seen == [[3.0 * i, float(i)] for i in range(5)]


def test_model_manager_lists_the_catalog():
  """The selector page reads this on every load; a broken constructor blanks the whole list."""
  from openpilot.selfdrive.modeld.model_manager import ModelManager

  class FakeParams:
    def get(self, key):
      return None

    def get_bool(self, key):
      return False

  mm = ModelManager(FakeParams())
  ids = [m["id"] for m in mm.snapshot(False)["models"]]
  assert ids[0] == "stock" and "ccm" in ids
  assert mm.onroad() is False
