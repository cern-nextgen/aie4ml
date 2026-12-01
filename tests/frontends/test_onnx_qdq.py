"""QDQ patterns a PyTorch-style export puts a quantizer behind: a Dense's bias and ReLU, a scale, and a residual sum
of operands quantized apart."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import (
    PART,
    TensorProto,
    assert_x86_matches_onnx,
    dq,
    helper,
    lower,
    make_model,
    numpy_helper,
    qdq,
    qparams,
)

ROWS, FEATURES = 16, 32


def _model(softmax=False, b1_frac=5, b1_step=1):
    """x -> MatMul -> Add(bias) -> Relu -> Q (uint8), then -> MatMul -> Mul(1/8) -> Q, then -> Softmax or a residual
    x + y (2^-5 + 2^-3 -> 2^-4): each quantizer sits after the ops it measures, so the frontend types the accumulators
    behind them."""
    rng = np.random.default_rng(3)
    nodes: list = []
    dq(nodes, 'x_q', 'x', 'x')
    dq(nodes, 'w1_q', 'w1', 'w1')
    dq(nodes, 'b1_q', 'b1', 'b1')
    nodes += [
        helper.make_node('MatMul', ['x', 'w1'], ['mm1'], name='fc1'),
        helper.make_node('Add', ['mm1', 'b1'], ['biased'], name='fc1_bias'),
        helper.make_node('Relu', ['biased'], ['relu'], name='fc1_relu'),
    ]
    qdq(nodes, 'relu', 'h', 'h')
    dq(nodes, 'w2_q', 'w2', 'w2')
    nodes += [
        helper.make_node('MatMul', ['h', 'w2'], ['mm2'], name='fc2'),
        helper.make_node('Mul', ['mm2', 'eighth'], ['scaled'], name='fc2_scale'),
    ]
    qdq(nodes, 'scaled', 'y', 'y')
    out = 'y'
    if softmax:
        nodes.append(helper.make_node('Softmax', ['y'], ['sm'], name='softmax', axis=-1))
        qdq(nodes, 'sm', 'p', 'p')
        out = 'p'
    else:
        nodes.append(helper.make_node('Add', ['x', 'y'], ['sum'], name='residual'))
        qdq(nodes, 'sum', 'r', 'r')
        out = 'r'
    return make_model(
        'qdq_patterns',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [ROWS, FEATURES])],
        outputs=[(out, TensorProto.FLOAT, [ROWS, FEATURES])],
        initializers=[
            *qparams('p', frac=8, unsigned=True),
            *qparams('x', frac=5),
            *qparams('w1', frac=7),
            *qparams('b1', frac=b1_frac),
            *qparams('h', frac=8, unsigned=True),
            *qparams('w2', frac=7),
            *qparams('y', frac=3),
            *qparams('r', frac=4),
            numpy_helper.from_array(rng.integers(-64, 64, (FEATURES, FEATURES), dtype=np.int8), 'w1_q'),
            numpy_helper.from_array(rng.integers(-32, 32, FEATURES, dtype=np.int8) * np.int8(b1_step), 'b1_q'),
            numpy_helper.from_array(rng.integers(-64, 64, (FEATURES, FEATURES), dtype=np.int8), 'w2_q'),
            numpy_helper.from_array(np.float32(0.125), 'eighth'),
        ],
    )


def test_quantizers_behind_a_bias_relu_and_scale_fold_into_the_dense_kernels(tmp_path):
    """The scale before y's quantizer is fc2's requantization, even with a Softmax after y that could scale its
    input: y's codes are the scaled product's, not fc2's."""
    ctx = lower(_model(softmax=True), tmp_path, part=PART)
    assert [node.op_type for node in ctx.ir.logical if not node.is_folded_view] == ['dense', 'dense', 'softmax']
    fc1, fc2, softmax = (ctx.ir.execution.get(name) for name in ('fc1_aie', 'fc2_aie', 'softmax_aie'))
    assert fc1.config.flags.use_bias and fc1.config.flags.use_relu
    assert 'output_scale' in fc2.node.attributes and 'input_scale' not in softmax.node.attributes


def test_a_residual_aligns_its_operands_to_the_finer_fixed_point(tmp_path):
    """fc2 fuses the residual sum: its rows (2^-3) shift onto x's finer fixed point (2^-5), the sum to r's (2^-4)."""
    fc2 = lower(_model(), tmp_path, part=PART).ir.execution.get('fc2_aie')
    residual = fc2.variant.kernel_params(fc2.node, fc2.config)['residual']
    assert (residual.rows_shift, residual.residual_shift, residual.shift) == (2, 0, 1)


def test_a_bias_finer_than_its_accumulator_is_an_error(tmp_path):
    """fc1 accumulates at 2^-12 (x 2^-5, w1 2^-7): a bias at 2^-13 with odd codes would round, the model's to fix;
    even codes lie on the accumulator's grid and lower."""
    with pytest.raises(ValueError, match="bias values are finer than the accumulator's 12 fraction bits"):
        lower(_model(b1_frac=13), tmp_path / 'odd', part=PART)
    lower(_model(b1_frac=13, b1_step=2), tmp_path / 'even', part=PART)


@pytest.mark.parametrize('four_bit', ['weights', 'activations'])
def test_a_four_bit_tensor_is_refused_as_int8_would_hold_it(tmp_path, four_bit):
    """No kernel computes in 4 bits: an INT4 weight, or a quantizer to INT4, is refused, naming int8, which holds its
    values exactly."""
    w_type, h_type = (
        (TensorProto.INT4, TensorProto.INT8) if four_bit == 'weights' else (TensorProto.INT8, TensorProto.INT4)
    )
    nodes: list = []
    dq(nodes, 'x_q', 'x', 'x')
    dq(nodes, 'w_q', 'w', 'w')
    nodes.append(helper.make_node('MatMul', ['x', 'w'], ['mm'], name='fc'))
    qdq(nodes, 'mm', 'y', 'y')
    model = make_model(
        'four_bit',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [ROWS, FEATURES])],
        outputs=[('y', TensorProto.FLOAT, [ROWS, FEATURES])],
        initializers=[
            *qparams('x', frac=5),
            helper.make_tensor('w_scale', TensorProto.FLOAT, [], [2.0**-3]),
            helper.make_tensor('w_zp', w_type, [], [0]),
            helper.make_tensor('w_q', w_type, [FEATURES, FEATURES], [i % 7 - 3 for i in range(FEATURES * FEATURES)]),
            helper.make_tensor('y_scale', TensorProto.FLOAT, [], [2.0**-2]),
            helper.make_tensor('y_zp', h_type, [], [0]),
        ],
        opset=21,
    )
    with pytest.raises(ValueError, match='int4 has no kernel, which compute in 8 bits and more; quantize it as int8'):
        lower(model, tmp_path, part=PART)


@pytest.mark.requires_vitis
def test_quantizers_behind_a_bias_relu_scale_and_residual_match_onnx(tmp_path):
    feeds = {'x_q': np.random.default_rng(5).integers(-64, 64, size=(ROWS, FEATURES), dtype=np.int8)}
    assert_x86_matches_onnx(_model(), feeds, {}, tmp_path, frac=4, max_code_diff=0, part=PART)
