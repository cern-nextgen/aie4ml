"""A Dense fused with the Add of a residual (dense_residual.cpp, the search's `fuse_residuals` rewrite): two residual
blocks, a = x + fc2(relu(fc1(x))) and out = fc3(relu(fc4(a))) + a, each sum's operands quantized apart. fc2 splits its
columns over a chain of two kernels holding all 32 rows, which AIE-MLv2 steps four row microtiles at a time
(dense_block4x2.cpp's loop); fc3 splits its rows over two chains of one kernel, 16 rows each, two microtiles a step.
AIE1 splits every layer's rows over eight chains."""

from __future__ import annotations

import numpy as np
import pytest
from aie4ml.frontends.onnx import from_onnx
from aie4ml.passes import ChooseParallelism, fuse_residuals
from aie4ml.passes.base import run_aie_passes
from aie4ml.pipeline import DEFAULT_PIPELINE
from helpers import (
    TensorProto,
    assert_aie_matches_onnx,
    dq,
    helper,
    lower,
    make_model,
    numpy_helper,
    parallelism,
    qdq,
    qparams,
)

ROWS, FEATURES = 32, 32
PARTS = {
    'aie1': 'xcvp2802-vsva5601-2MHP-e-S',
    'aie-ml': 'xcve2802-vsvh1760-2mp-e-s',
    'aie-mlv2': 'xc2ve3858-ssva2112-2mp-e-s',
}
DIRECTIVES = {'fc2': parallelism(1, cas_length=2, contract='inner'), 'fc3': parallelism(2, contract='outer')}
# AIE1 has no memory tile to re-tile between those splits: every layer splits its rows as the one before it
AIE1_DIRECTIVES = {name: parallelism(8, contract='outer') for name in ('fc1', 'fc2', 'fc3', 'fc4')}
# the residual coarser than the rows it is added to, a bias and a ReLU before each sum, fc2's columns over two chains
CASES = {
    'rows coarser': ({}, DIRECTIVES),
    'residual coarser': (
        {'rows_fracs': (6, 5), 'down_bias_relu': True},
        {**DIRECTIVES, 'fc2': parallelism(2, cas_length=2, contract='inner')},
    ),
}


def _case(case, generation):
    model, directives = CASES[case]
    return _model(**model), AIE1_DIRECTIVES if generation == 'aie1' else directives


def _model(sum_read_elsewhere=False, a_frac=4, rows_fracs=(3, 2), down_bias_relu=False):
    rng = np.random.default_rng(11)
    nodes: list = []
    dq(nodes, 'x_q', 'x', 'x')
    initializers = [*qparams('x', frac=5), *qparams('a', frac=a_frac), *qparams('out', frac=4)]
    blocks = (('x', rows_fracs[0], 'a', False), ('a', rows_fracs[1], 'out', True))
    for block, (source, rows_frac, sum_name, rows_first) in enumerate(blocks):
        up, down = ('fc1', 'fc2') if block == 0 else ('fc4', 'fc3')
        for name in (up, down):
            dq(nodes, f'{name}_w_q', f'{name}_w', f'{name}_w')
            initializers += [
                *qparams(f'{name}_w', frac=7),
                numpy_helper.from_array(rng.integers(-64, 64, (FEATURES, FEATURES), dtype=np.int8), f'{name}_w_q'),
            ]
        dq(nodes, f'{up}_b_q', f'{up}_b', f'{up}_b')
        initializers += [
            *qparams(f'{up}_b', frac=5),
            numpy_helper.from_array(rng.integers(-32, 32, FEATURES, dtype=np.int8), f'{up}_b_q'),
            *qparams(f'{up}_h', frac=8, unsigned=True),
            *qparams(f'{down}_y', frac=rows_frac),
        ]
        nodes += [
            helper.make_node('MatMul', [source, f'{up}_w'], [f'{up}_mm'], name=up),
            helper.make_node('Add', [f'{up}_mm', f'{up}_b'], [f'{up}_biased'], name=f'{up}_bias'),
            helper.make_node('Relu', [f'{up}_biased'], [f'{up}_relu'], name=f'{up}_relu'),
        ]
        qdq(nodes, f'{up}_relu', f'{up}_hd', f'{up}_h')
        nodes.append(helper.make_node('MatMul', [f'{up}_hd', f'{down}_w'], [f'{down}_mm'], name=down))
        rows = f'{down}_mm'
        if down_bias_relu:
            dq(nodes, f'{down}_b_q', f'{down}_b', f'{down}_b')
            initializers += [
                *qparams(f'{down}_b', frac=5),
                numpy_helper.from_array(rng.integers(-32, 32, FEATURES, dtype=np.int8), f'{down}_b_q'),
            ]
            nodes += [
                helper.make_node('Add', [rows, f'{down}_b'], [f'{down}_biased'], name=f'{down}_bias'),
                helper.make_node('Relu', [f'{down}_biased'], [f'{down}_relu'], name=f'{down}_relu'),
            ]
            rows = f'{down}_relu'
        qdq(nodes, rows, f'{down}_yd', f'{down}_y')
        operands = [f'{down}_yd', source] if rows_first else [source, f'{down}_yd']
        nodes.append(helper.make_node('Add', operands, [f'{sum_name}_sum'], name=f'{sum_name}_add'))
        qdq(nodes, f'{sum_name}_sum', sum_name, sum_name)
    outputs = [('out', TensorProto.FLOAT, [ROWS, FEATURES])]
    if sum_read_elsewhere:
        outputs.append(('fc2_yd', TensorProto.FLOAT, [ROWS, FEATURES]))
    return make_model(
        'dense_residual',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [ROWS, FEATURES])],
        outputs=outputs,
        initializers=initializers,
    )


def _searched(model, tmp_path, part, directives=None):
    """The graph the design search starts from, before the rewrites it weighs."""
    config = {'Part': part, 'LayerDirectives': dict(directives or {})}
    aie_model = from_onnx(model, config, output_dir=str(tmp_path / 'proj'), project_name='proj')
    run_aie_passes(aie_model.context, [cls() for cls in DEFAULT_PIPELINE[: DEFAULT_PIPELINE.index(ChooseParallelism)]])
    return aie_model.context


def _adds(ctx):
    return [node.name for node in ctx.ir.logical if node.op_type == 'add']


def test_each_dense_fuses_the_sum_its_rows_alone_feed(tmp_path):
    ctx = _searched(_model(), tmp_path, PARTS['aie-ml'], DIRECTIVES)
    assert fuse_residuals(ctx) and [node.op_type for node in ctx.ir.logical] == ['dense'] * 4


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('generation', sorted(PARTS))
def test_the_search_keeps_the_fused_sums_where_they_save_their_tiles(tmp_path, generation, case):
    """The Vitis test below builds this design: the search's choice, in the default 'resource' ranking."""
    model, directives = _case(case, generation)
    ctx = lower(model, tmp_path, directives, part=PARTS[generation])
    assert ctx.ir.optimizer['rewrites'] == ['fuse_residuals']
    if generation != 'aie1':
        variants = [ctx.ir.execution.get(name).variant.variant_id for name in ('fc2_aie', 'fc3_aie')]
        assert variants == ['dense.b.r.residual.v1', 'dense.b.r.row.residual.v1']
    coarser = case == 'residual coarser'
    for name in ('fc2_aie', 'fc3_aie'):
        inst = ctx.ir.execution.get(name)
        shifts = inst.variant.kernel_params(inst.node, inst.config)['residual']
        assert (shifts.residual_shift > 0, shifts.rows_shift > 0) == (coarser, not coarser)
    # the residual fused after the weights is never taken for a bias
    biased = CASES[case][0].get('down_bias_relu', False)
    assert all(
        (ctx.ir.execution.get(name).artifacts['packed_bias'] is not None) == biased for name in ('fc2_aie', 'fc3_aie')
    )


def test_a_sum_finer_than_both_its_terms_is_an_error_not_a_refusal(tmp_path):
    """x (frac 5) + fc2's rows (frac 3) into a at frac 6: no kernel, fused or not, sums them exactly that fine, which
    is the model's, so lowering says so rather than refusing every design."""
    with pytest.raises(ValueError, match='finer than both terms'):
        lower(_model(a_frac=6), tmp_path, DIRECTIVES, part=PARTS['aie-ml'])


def test_rows_read_beyond_the_sum_keep_it_an_add(tmp_path):
    ctx = _searched(_model(sum_read_elsewhere=True), tmp_path, PARTS['aie-ml'], DIRECTIVES)
    fuse_residuals(ctx)
    assert _adds(ctx) == ['a_add_aie']


def test_an_add_option_short_of_a_vector_is_refused_not_an_error(tmp_path):
    """A one-row sum the search would give AIE-ML's add kernel in less than one 64-element vector: that option is
    refused, and the search lowers the model through the options left."""
    rows, features = 1, 8
    nodes: list = []
    dq(nodes, 'x_q', 'x', 'x')
    dq(nodes, 'w_q', 'w', 'w')
    nodes.append(helper.make_node('MatMul', ['x', 'w'], ['mm'], name='fc'))
    qdq(nodes, 'mm', 'yd', 'y')
    nodes.append(helper.make_node('Add', ['yd', 'x'], ['sum'], name='add'))
    qdq(nodes, 'sum', 'out', 'out')
    weights = np.random.default_rng(3).integers(-64, 64, (features, features), dtype=np.int8)
    initializers = [*qparams('x', frac=4), *qparams('w', frac=7), *qparams('y', frac=4), *qparams('out', frac=3)]
    model = make_model(
        'small_residual',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [rows, features])],
        outputs=[('out', TensorProto.FLOAT, [rows, features])],
        initializers=[*initializers, numpy_helper.from_array(weights, 'w_q')],
    )
    ctx = lower(model, tmp_path, {'fc': parallelism(1, contract='inner')}, part=PARTS['aie-ml'])
    assert {inst.variant.op_type for inst in ctx.ir.execution} <= {'dense', 'add'}


def test_a_dense_on_streams_keeps_its_sum_an_add(tmp_path):
    """No stream variant fuses a residual: a Dense asked for stream ports leaves its sum to the Add."""
    ctx = _searched(_model(), tmp_path, PARTS['aie-mlv2'], {'fc2': {'ports': {'outputs': 'stream'}}})
    fuse_residuals(ctx)
    assert _adds(ctx) == ['a_add_aie']


def test_parallel_branches_each_fuse_one_sum(tmp_path):
    """out = (h + fc2(relu(fc1(h)))) + fc4(relu(fc3(h))), as a block with parallel branches sums them: the first sum
    fuses into fc2, the second, whose first operand fc2 writes, into fc4."""
    rng = np.random.default_rng(13)
    nodes: list = []
    dq(nodes, 'x_q', 'h', 'x')
    initializers = [*qparams('x', frac=5), *qparams('s1', frac=4), *qparams('out', frac=4)]
    for up, down in (('fc1', 'fc2'), ('fc3', 'fc4')):
        for name in (up, down):
            dq(nodes, f'{name}_w_q', f'{name}_w', f'{name}_w')
            initializers += [
                *qparams(f'{name}_w', frac=7),
                numpy_helper.from_array(rng.integers(-64, 64, (FEATURES, FEATURES), dtype=np.int8), f'{name}_w_q'),
            ]
        initializers += [*qparams(f'{up}_h', frac=8, unsigned=True), *qparams(f'{down}_y', frac=3)]
        nodes += [
            helper.make_node('MatMul', ['h', f'{up}_w'], [f'{up}_mm'], name=up),
            helper.make_node('Relu', [f'{up}_mm'], [f'{up}_relu'], name=f'{up}_relu'),
        ]
        qdq(nodes, f'{up}_relu', f'{up}_hd', f'{up}_h')
        nodes.append(helper.make_node('MatMul', [f'{up}_hd', f'{down}_w'], [f'{down}_mm'], name=down))
        qdq(nodes, f'{down}_mm', f'{down}_yd', f'{down}_y')
    nodes.append(helper.make_node('Add', ['h', 'fc2_yd'], ['s1_sum'], name='s1_add'))
    qdq(nodes, 's1_sum', 's1', 's1')
    nodes.append(helper.make_node('Add', ['s1', 'fc4_yd'], ['out_sum'], name='out_add'))
    qdq(nodes, 'out_sum', 'out', 'out')
    model = make_model(
        'parallel_residual',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [ROWS, FEATURES])],
        outputs=[('out', TensorProto.FLOAT, [ROWS, FEATURES])],
        initializers=initializers,
    )
    ctx = _searched(model, tmp_path, PARTS['aie-ml'])
    assert fuse_residuals(ctx) and [node.op_type for node in ctx.ir.logical] == ['dense'] * 4
    residuals = {n.name: [t.name for t in n.inputs if n.roles.get(t.name) == 'residual'] for n in ctx.ir.logical}
    assert residuals == {'fc1_aie': [], 'fc2_aie': ['x_q'], 'fc3_aie': [], 'fc4_aie': ['s1_sum']}


@pytest.mark.requires_vitis
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('generation', sorted(PARTS))
def test_dense_residual_matches_onnx(tmp_path, generation, case):
    feeds = {'x_q': np.random.default_rng(12).integers(-64, 64, size=(ROWS, FEATURES), dtype=np.int8)}
    model, directives = _case(case, generation)
    assert_aie_matches_onnx(model, feeds, directives, tmp_path, frac=4, max_code_diff=0, part=PARTS[generation])
