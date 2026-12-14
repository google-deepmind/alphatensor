# Copyright 2022 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Tests for the block-addition count and exactness of `algorithm_from_factors`.

The factorizations are used on blocks, so every linear form (each of the 49
operands on either side and each of the 16 output blocks) is a sum of blocks.
These tests count the block additions in the traced program and check that the
result is exact for integer-valued inputs.
"""

import collections

from absl.testing import absltest
import jax
from jax.experimental import enable_x64
import jax.numpy as jnp
import numpy as np

from alphatensor.benchmarking import factorizations
from alphatensor.benchmarking import utils

_FACTORIZATIONS = {
    'AlphaTensorGPU': factorizations.get_4x4x4_alphatensor_gpu,
    'AlphaTensorTPU': factorizations.get_4x4x4_alphatensor_tpu,
    'StrassenSquared': factorizations.get_4x4x4_strassen_squared,
}

# Upper bounds on block additions (add + sub) of the shared-sub-sum program,
# and the number of block products.
_MAX_ADDITIONS = {
    'AlphaTensorGPU': 168,
    'AlphaTensorTPU': 211,
    'StrassenSquared': 209,
}
_NUM_PRODUCTS = 49

# Program sizes (U, V, W) of the greedy programs, folded signs included.
_STEPS = {
    'AlphaTensorGPU': (46, 46, 76),
    'AlphaTensorTPU': (59, 59, 93),
    'StrassenSquared': (59, 59, 91),
}

# Primitive counts of the flat (term by term) implementation.
_FLAT_ADDITIONS = {
    'AlphaTensorGPU': 474,
    'AlphaTensorTPU': 318,
    'StrassenSquared': 318,
}


def _primitive_counts(factors, **kwargs):
  blocks = [[jnp.ones((2, 2), jnp.float32)] * 4 for _ in range(4)]
  jaxpr = jax.make_jaxpr(utils.algorithm_from_factors(factors, **kwargs))(
      blocks, blocks)
  return collections.Counter(str(e.primitive) for e in jaxpr.jaxpr.eqns)


def _additions(counts):
  return counts['add'] + counts['sub'] + counts['add_any']


class AdditionCountTest(absltest.TestCase):
  """Counts block additions in the traced algorithm."""

  def _check_counts(self, name):
    counts = _primitive_counts(_FACTORIZATIONS[name]())
    self.assertLessEqual(_additions(counts), _MAX_ADDITIONS[name])
    self.assertEqual(counts['mul'], 0)
    self.assertEqual(counts['neg'], 0)
    self.assertEqual(counts['dot_general'], _NUM_PRODUCTS)

  def testAdditionCountAlphaTensorGPU(self):
    self._check_counts('AlphaTensorGPU')

  def testAdditionCountAlphaTensorTPU(self):
    self._check_counts('AlphaTensorTPU')

  def testAdditionCountStrassenSquared(self):
    self._check_counts('StrassenSquared')

  def testFlatPathUnchanged(self):
    for name, factory in _FACTORIZATIONS.items():
      counts = _primitive_counts(factory(), shared_additions=False)
      self.assertEqual(counts['dot_general'], _NUM_PRODUCTS)
      self.assertEqual(_additions(counts), _FLAT_ADDITIONS[name])
      self.assertEqual(counts['neg'], 0)
    counts = _primitive_counts(
        factorizations.get_4x4x4_alphatensor_gpu(), shared_additions=False)
    self.assertEqual(counts['mul'], 588)


class ProgramTest(absltest.TestCase):
  """Checks that the programs expand to the factor matrices."""

  def testProgramsExpandToFactors(self):
    from alphatensor.benchmarking import additions  # pylint: disable=g-import-not-at-top
    for name, factory in _FACTORIZATIONS.items():
      u, v, w = factory()
      w = w.reshape(4, 4, -1).transpose(1, 0, 2).reshape(16, -1)
      programs = []
      for matrix in (u.T, v.T):
        program = additions.greedy_program(matrix)
        np.testing.assert_array_equal(additions.expand(program), matrix)
        programs.append(program)
      sigma = (additions.output_signs(programs[0]) *
               additions.output_signs(programs[1]))
      folded = w * sigma[None, :]
      program = additions.greedy_program(folded)
      np.testing.assert_array_equal(additions.expand(program), folded)
      np.testing.assert_array_equal(
          additions.output_signs(program), np.ones(16, dtype=np.int64))
      programs.append(program)
      self.assertEqual(
          tuple(additions.num_additions(p) for p in programs), _STEPS[name])


class IntegerExactnessTest(absltest.TestCase):
  """Integer-valued float64 inputs must give exactly A @ B."""

  def testIntegerExact(self):
    rng = np.random.RandomState(0)
    full_a = rng.randint(-8, 9, size=(256, 256)).astype(np.float64)
    full_b = rng.randint(-8, 9, size=(256, 256)).astype(np.float64)
    expected = full_a @ full_b
    with enable_x64():
      a = utils.block_split(jnp.asarray(full_a), 4, 4)
      b = utils.block_split(jnp.asarray(full_b), 4, 4)
      for name, factory in _FACTORIZATIONS.items():
        arms = [{}]
        code = utils.algorithm_from_factors.__code__
        if 'shared_additions' in code.co_varnames:
          arms.append({'shared_additions': False})
        for kwargs in arms:
          with self.subTest(name=name, **kwargs):
            algorithm = utils.algorithm_from_factors(factory(), **kwargs)
            actual = np.bmat([[np.asarray(x) for x in row]
                              for row in algorithm(a, b)])
            self.assertEqual(actual.dtype, np.float64)
            np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
  absltest.main()
