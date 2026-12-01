"""Dense: its workload features, the kernel parameters its code does not read, and how calibration exercises it."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from ...errors import ConfigRefused
from . import CalibrationSpace, CostDescriptor, Model, sizes
from .matmul import tiling_trips
from .onnx_models import dequantize, graph_input, model, quant, requantize, zeros

FRAC = 4


def dense_layers(
    name: str, rows: int, widths, layers, point: Dict[str, Any], residual: bool = False, pool: int = 0
) -> Tuple[Any, Dict[str, Any], Dict]:
    """Dense layers L1, L2, ... from widths[0] to widths[-1] features through integer QDQ, each with the point's
    operand widths, bias and ReLU; `layers` gives each its directives. With `residual`, the last one's output plus a
    second input, r, of its shape: the sum the last layer fuses. With `pool`, the average of each run of that many of
    the last one's rows, in its lane: the pool the last layer fuses."""
    import numpy as np
    from onnx import helper, numpy_helper

    rng = np.random.default_rng(0)
    act, weight, out = point['act_bits'], point['weight_bits'], point['out_bits']
    inits = quant('a0', act, FRAC)
    nodes = [dequantize('a0', 'a0')]
    for i, (k, n) in enumerate(zip(widths, widths[1:]), start=1):
        last = i == len(widths) - 1
        inits += [
            numpy_helper.from_array(rng.integers(-4, 5, size=(k, n)).astype(f'int{weight}'), f'w{i}_q'),
            *quant(f'w{i}', weight, FRAC),
            *quant(f'a{i}', out if last else act, FRAC),
        ]
        nodes.append(dequantize(f'w{i}', f'w{i}'))
        operands = [f'a{i - 1}', f'w{i}']
        if point['bias']:
            inits += [
                numpy_helper.from_array(rng.integers(-64, 64, size=(n,), dtype=np.int32), f'b{i}_q'),
                *quant(f'b{i}', 32, 2 * FRAC),
            ]
            nodes.append(dequantize(f'b{i}', f'b{i}'))
            operands.append(f'b{i}')
        nodes.append(helper.make_node('Gemm' if point['bias'] else 'MatMul', operands, [f'mm{i}'], name=f'L{i}'))
        result = f'mm{i}'
        if point['relu']:
            nodes.append(helper.make_node('Relu', [result], [f'mm{i}_r']))
            result = f'mm{i}_r'
        nodes += requantize(result, f'a{i}', 'y' if last and not (residual or pool) else f'a{i}')
    inputs = {'a0_q': (act, False, (rows, widths[0]))}
    if residual:
        inputs['r_q'] = (out, False, (rows, widths[-1]))
        inits += [*quant('r', out, FRAC), *quant('y', out, FRAC)]
        nodes += [dequantize('r', 'r'), helper.make_node('Add', [f'a{len(widths) - 1}', 'r'], ['sum'], name='residual')]
        nodes += requantize('sum', 'y', 'y')
    if pool:
        last = f'a{len(widths) - 1}'
        runs = np.array([rows // pool, pool, widths[-1]], np.int64)
        inits += [numpy_helper.from_array(runs, 'runs'), numpy_helper.from_array(np.array([1], np.int64), 'run_axis')]
        inits += quant('y', out, FRAC)
        nodes += [
            helper.make_node('Reshape', [last, 'runs'], ['run_rows']),
            helper.make_node('ReduceMean', ['run_rows', 'run_axis'], ['pooled'], name='pool', keepdims=0),
            *requantize('pooled', 'y', 'y'),
        ]
    shape = (rows // pool if pool else rows, widths[-1])
    graph = model(name, nodes, [graph_input(n, b, s, u) for n, (b, u, s) in inputs.items()], shape, inits)
    return graph, {f'L{i + 1}': directives for i, directives in enumerate(layers)}, zeros(inputs)


def _dense_model(name: str, point: Dict[str, Any], length: int, variant) -> Model:
    """One Dense layer whose `length` tiles each compute `point`'s rows, k and n, pooling runs of `point`'s pool rows
    (0: none) where the variant fuses a pool. A pool its variant does not fuse is refused before lowering, which
    would only select another variant."""
    pooled = 'average_pool' in variant.supported_fusions
    if pooled != bool(point['pool']) or pooled and point['rows'] % point['pool']:
        raise ConfigRefused(f'{name}: {variant.variant_id} pools no runs of {point["pool"]} of {point["rows"]} rows.')
    directives = {
        'ports': {'inputs': variant.input_port_kind, 'outputs': variant.output_port_kind},
        'parallelism': {'cas_num': 1, 'cas_length': length, 'contract': variant.contract},
    }
    residual = 'residual' in variant.supported_fusions
    widths = (point['k'] * length, point['n'])
    return dense_layers(name, point['rows'], widths, [directives], point, residual, point['pool'])


def _dense_trips(params: Mapping[str, Any]) -> Tuple[int, ...]:
    """The block kernels' loops (`tiling_trips`); a pooled kernel's rows as its runs and each run's steps."""
    trips = tiling_trips(params)
    if 'pool.rows' not in params:
        return trips
    steps = params['pool.rows'] // (params['microtiling.microtile_m'] * params['row_blocks'])
    return (params['pool.groups'], steps, *trips[1:])


DENSE = CostDescriptor(
    # and a pooled kernel's: its runs' rows, their number, and its output rows
    features=('full_outer', 'tile_inner_lhs', 'tile_inner_rhs', 'pool.rows', 'pool.groups', 'pool.extent'),
    not_code=(
        # a run-time operand: shifts 0 to 31 compiled to one schedule in every cascade role; a fraction only sets it
        'shift',
        'precision.*.frac',
        # signed or unsigned is a scale to the array; the width (precision.*.width) sets the code
        'precision.*.format',
        # read by the graph only -- ports, placement, static_asserts -- never by a kernel's run code
        'parallelism.cas_num',
        'parallelism.cas_length',
        'full_inner_lhs',
        'full_inner_rhs',
        'tile_inner_lhs_raw',
        'tile_inner_rhs_raw',
        'bank_mem_bytes',
        'alternating_horizontal',
        # the design's tensor names and routes; the kernel's own tile is its features
        'io_views',
        'io_route',
        # a fused residual's shifts, as the Dense's own; a fused pool's (2 and 6 compile to one plan in every role)
        'residual.*',
        'pool.shift',
    ),
    space=CalibrationSpace(
        choices={
            'act_bits': (8, 16),
            'weight_bits': (8, 16),
            'out_bits': (8, 16),  # QuantizeLinear has no int32 output: a wider one is no ONNX model
            'bias': (False, True),
            'relu': (False, True),
            'pool': (0, 8, 16, 32, 64),  # an average's run of rows: a power of two
        },
        # from one sample (the one-row-block kernel) to the row blocks a tiling widens to: every code group a shape
        # selects, at its least work and up to the tile's memory
        shape={'rows': (1, 2, 4, *sizes(8, 512)), 'k': (8, *sizes(16, 512)), 'n': (8, *sizes(16, 512))},
        lengths=(1, 3),
        build=_dense_model,
    ),
    trips=_dense_trips,
    # a stream kernel's class names its role, then the ends it streams (dense_bias_relu_stream.h)
    roles={
        f'{role}_stream{ends}': role for role in ('single', 'first', 'middle', 'last') for ends in ('', '_in', '_out')
    },
)
