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

"""Straight-line programs of signed additions for sets of linear forms.

A matrix multiplication algorithm applies three integer matrices to blocks: the
encoders for the left and the right operand and the decoder. Computing every
row of such a matrix from scratch costs (nonzeros - 1) block additions per row.
Rows share sub-sums, so a `LinearProgram` computes all rows together with fewer
binary additions. Because the program only adds and subtracts its inputs, it
computes the same integer linear forms over any abelian group, in particular
over blocks of a matrix.
"""

import dataclasses
import itertools
from typing import Dict, List, Sequence, Tuple, TypeVar

import numpy as np

T = TypeVar('T')

# (i, s_i, j, s_j) defines the new variable s_i * x_i + s_j * x_j. Variables
# 0, ..., num_inputs - 1 are the inputs; step t defines variable num_inputs + t.
Step = Tuple[int, int, int, int]


@dataclasses.dataclass(frozen=True)
class LinearProgram:
  """A straight-line program of binary signed additions.

  Attributes:
    num_inputs: Number of input variables.
    steps: The additions, in topological order.
    outputs: For each output, a pair (variable, sign) with sign in {-1, 1}.
  """
  num_inputs: int
  steps: Tuple[Step, ...]
  outputs: Tuple[Tuple[int, int], ...]


_Row = Dict[int, int]


def _rows_of(matrix: np.ndarray) -> List[_Row]:
  return [{int(j): int(matrix[o, j]) for j in np.nonzero(matrix[o])[0]}
          for o in range(matrix.shape[0])]


def _extract_pairs(rows: List[_Row], num_inputs: int,
                   min_count: int) -> List[_Row]:
  """Repeatedly extracts the most frequent signed pair of variables.

  Args:
    rows: Output rows as {variable: coefficient}; modified in place.
    num_inputs: Number of input variables.
    min_count: A pair is extracted only if it occurs at least this often.
  Returns:
    The definitions of the new variables num_inputs, num_inputs + 1, ...
  """
  defs = []
  next_var = num_inputs
  while True:
    counts = {}
    for row in rows + defs:
      for a, b in itertools.combinations(sorted(row), 2):
        key = (a, b, row[a] * row[b])
        counts[key] = counts.get(key, 0) + 1
    if not counts:
      break
    # Ties are broken towards the smallest (a, b), then first inserted.
    key, count = max(counts.items(),
                     key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
    if count < min_count:
      break
    a, b, sign = key
    new = next_var
    next_var += 1
    for row in rows + defs:
      if a in row and b in row and row[a] * row[b] == sign:
        sign_a = row[a]
        del row[a]
        del row[b]
        row[new] = sign_a
    defs.append({a: 1, b: sign})
  return defs


def _inline_single_use(num_inputs: int, defs: List[_Row],
                       rows: List[_Row]) -> Tuple[List[_Row], List[_Row]]:
  """Inlines definitions used at most once and renumbers topologically."""
  defs = [dict(d) for d in defs]
  rows = [dict(r) for r in rows]
  live = list(defs)  # Entries are set to None once inlined.
  changed = True
  while changed:
    changed = False
    for t in range(len(live)):
      var = num_inputs + t
      if live[t] is None:
        continue
      users = [r for r in [d for d in live if d is not None] + rows
               if var in r]
      if len(users) == 1 and live[t]:
        user = users[0]
        sign = user.pop(var)
        for k, sk in live[t].items():
          assert k not in user
          user[k] = sign * sk
        live[t] = None
        changed = True
      elif not users:
        live[t] = None
        changed = True
  remap = {i: i for i in range(num_inputs)}
  new_defs = []
  left = {num_inputs + t: d for t, d in enumerate(live) if d is not None}
  while left:
    ready = [v for v, d in left.items() if all(k in remap for k in d)]
    assert ready
    for v in sorted(ready):
      remap[v] = num_inputs + len(new_defs)
      new_defs.append(left.pop(v))
  new_defs = [{remap[k]: s for k, s in d.items()} for d in new_defs]
  rows = [{remap[k]: s for k, s in r.items()} for r in rows]
  return new_defs, rows


def greedy_program(matrix: np.ndarray) -> LinearProgram:
  """Returns a program computing the rows of an integer matrix.

  Common sub-sums are found greedily: the signed pair of variables that
  occurs most often (at least twice) across the rows and across earlier
  extractions becomes a new variable. Variables used once are inlined and the
  remaining sums are chained left to right into binary additions. The result
  is deterministic and, for the 16 x 49 and 49 x 16 matrices of the 4x4x4
  factorizations, takes milliseconds.

  Args:
    matrix: [num_outputs, num_inputs] integer matrix with entries in {-1, 0, 1}.
  Returns:
    A program with `expand(program) == matrix`.
  """
  matrix = np.asarray(matrix)
  if not np.all(np.isin(matrix, (-1, 0, 1))):
    raise ValueError('greedy_program requires entries in {-1, 0, 1}.')
  num_inputs = matrix.shape[1]
  rows = _rows_of(matrix)
  defs = _extract_pairs(rows, num_inputs, min_count=2)
  defs, rows = _inline_single_use(num_inputs, defs, rows)

  steps = []
  ref = {i: (i, 1) for i in range(num_inputs)}

  def chain(terms: _Row) -> Tuple[int, int]:
    items = [(ref[v][0], ref[v][1] * s) for v, s in sorted(terms.items())]
    var, sign = items[0]
    for var2, sign2 in items[1:]:
      steps.append((var, sign, var2, sign2))
      var, sign = num_inputs + len(steps) - 1, 1
    return var, sign

  for t, d in enumerate(defs):
    ref[num_inputs + t] = chain(d)
  outputs = tuple(chain(r) for r in rows)
  return LinearProgram(num_inputs, tuple(steps), outputs)


def expand(program: LinearProgram) -> np.ndarray:
  """Returns the integer [num_outputs, num_inputs] matrix `program` computes."""
  n = program.num_inputs
  forms = [np.eye(n, dtype=np.int64)[i] for i in range(n)]
  for i, si, j, sj in program.steps:
    forms.append(si * forms[i] + sj * forms[j])
  return np.array([s * forms[v] for v, s in program.outputs]).reshape(
      len(program.outputs), n)


def num_additions(program: LinearProgram) -> int:
  """Returns the number of binary additions of `program`."""
  return len(program.steps)


def _variable_signs(program: LinearProgram) -> List[int]:
  """Signs of the materialised values: true value = sign * materialised."""
  signs = [1] * program.num_inputs
  for i, si, j, sj in program.steps:
    both_negative = si * signs[i] < 0 and sj * signs[j] < 0
    signs.append(-1 if both_negative else 1)
  return signs


def output_signs(program: LinearProgram) -> np.ndarray:
  """Returns, per output, the sign relating `apply_program` to the true value.

  `apply_program` never negates a block. When both operands of a step carry a
  minus sign, it adds them and records the minus sign statically. The true
  output equals `output_signs(program)[o] * apply_program(program, x)[o]`.
  """
  signs = _variable_signs(program)
  return np.array([s * signs[v] for v, s in program.outputs], dtype=np.int64)


def apply_program(program: LinearProgram, xs: Sequence[T]) -> List[T]:
  """Evaluates `program` on `xs` using only `+` and `-`.

  Args:
    program: The program to evaluate.
    xs: The inputs; any type supporting `+` and `-`, e.g. arrays.
  Returns:
    The materialised outputs. The true outputs are these values multiplied by
    `output_signs(program)`; no negation or scalar multiplication is emitted.
  """
  assert len(xs) == program.num_inputs
  values = list(xs)
  signs = _variable_signs(program)
  for i, si, j, sj in program.steps:
    ci, cj = si * signs[i], sj * signs[j]
    if ci > 0 and cj > 0:
      values.append(values[i] + values[j])
    elif ci > 0:
      values.append(values[i] - values[j])
    elif cj > 0:
      values.append(values[j] - values[i])
    else:
      values.append(values[i] + values[j])
  return [values[v] for v, _ in program.outputs]
