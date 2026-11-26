"""The Dense buffer kernels by row microtiles per step: one for a single sample (dense_vector.cpp), four for an int8
batch on AIE-MLv2 whose rows allow it (dense_block4x2.cpp), two otherwise (dense_bias_relu.cpp)."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import (
    PART,
    TensorProto,
    assert_aie_matches_onnx,
    assert_x86_matches_onnx,
    direct_edges,
    helper,
    lower,
    make_model,
    numpy_helper,
    qdq,
)

AIE1_PART = 'xcvp2802-vsva5601-2MHP-e-S'
MLV2_PART = 'xc2ve3858-ssva2112-2mp-e-s'
PARTS = {'aie1': AIE1_PART, 'aie-ml': PART, 'aie-mlv2': MLV2_PART}
K, HIDDEN, CLASSES = 96, 32, 16


def _qparams(prefix: str, frac: int, elem_type: int = TensorProto.INT8) -> list:
    return [
        helper.make_tensor(f'{prefix}_scale', TensorProto.FLOAT, [], [float(2.0**-frac)]),
        helper.make_tensor(f'{prefix}_zp', elem_type, [], [0]),
    ]


def _mlp(rows: int = 1):
    """`d0` with a bias and a ReLU, `d1` with a ReLU only, `d2` with neither."""
    rng = np.random.default_rng(7)
    shapes = {'d0': (K, HIDDEN), 'd1': (HIDDEN, HIDDEN), 'd2': (HIDDEN, CLASSES)}
    inits = [*_qparams('x', 4)]
    nodes = [helper.make_node('DequantizeLinear', ['x_q', 'x_scale', 'x_zp'], ['x'])]
    src = 'x'
    for name, (k, n) in shapes.items():
        inits += [numpy_helper.from_array(rng.integers(-8, 8, size=(k, n), dtype=np.int8), f'{name}_w_q')]
        inits += [*_qparams(f'{name}_w', 4), *_qparams(f'{name}o', 3)]
        nodes.append(
            helper.make_node('DequantizeLinear', [f'{name}_w_q', f'{name}_w_scale', f'{name}_w_zp'], [f'{name}_w'])
        )
        if name == 'd0':
            inits += [numpy_helper.from_array(rng.integers(-256, 256, size=(n,), dtype=np.int32), 'd0_b_q')]
            inits += _qparams('d0_b', 8, TensorProto.INT32)
            nodes.append(helper.make_node('DequantizeLinear', ['d0_b_q', 'd0_b_scale', 'd0_b_zp'], ['d0_b']))
            nodes.append(helper.make_node('Gemm', [src, 'd0_w', 'd0_b'], ['d0_mm'], name=name))
        else:
            nodes.append(helper.make_node('MatMul', [src, f'{name}_w'], [f'{name}_mm'], name=name))
        pre_q = f'{name}_mm'
        if name != 'd2':
            nodes.append(helper.make_node('Relu', [pre_q], [f'{name}_relu'], name=f'{name}_relu'))
            pre_q = f'{name}_relu'
        src = 'y' if name == 'd2' else f'{name}_out'
        qdq(nodes, pre_q, src, f'{name}o')
    return make_model(
        'dense_vector_mlp',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [rows, K])],
        outputs=[('y', TensorProto.FLOAT, [rows, CLASSES])],
        initializers=inits,
    )


# Two chains of a first, a middle and a last kernel, a first and a last kernel reading one chain each, then a
# single kernel.
SPLIT = {
    'd0': {'parallelism': {'cas_num': 2, 'cas_length': 3}},
    'd1': {'parallelism': {'cas_num': 1, 'cas_length': 2}},
    'd2': {'parallelism': {'cas_num': 1, 'cas_length': 1}},
}


@pytest.mark.parametrize('part', PARTS.values(), ids=PARTS.keys())
def test_one_sample_takes_one_row_block(tmp_path, part):
    """One sample is one microtile of rows, which a Dense of the same microtile reads directly: the chain stays
    direct. A batch takes no vector kernel."""
    ctx = lower(_mlp(), tmp_path / 'one', SPLIT, part=part)
    for name in ('d0_aie', 'd1_aie', 'd2_aie'):
        inst = ctx.ir.execution.get(name)
        assert inst.variant.variant_id == 'dense.b.r.vector.v1'
        assert inst.port_views[inst.inputs[0].tensor].full[0] == inst.config.microtiling.microtile_m
    assert {('d0_aie', 'd1_aie'), ('d1_aie', 'd2_aie')} <= direct_edges(ctx) and ctx.ir.physical.plan['buffers'] == []

    batch = lower(_mlp(rows=8), tmp_path / 'eight', SPLIT, part=part)
    assert 'dense.b.r.vector.v1' not in {inst.variant.variant_id for inst in batch.ir.execution}


@pytest.mark.requires_vitis
@pytest.mark.parametrize('part', PARTS.values(), ids=PARTS.keys())
def test_one_sample_matches_onnx(tmp_path, part):
    feeds = np.random.default_rng(9).integers(-60, 60, size=(4, 1, K), dtype=np.int8)
    assert_aie_matches_onnx(
        _mlp(),
        {'x_q': feeds},
        SPLIT,
        tmp_path,
        frac=3,
        max_code_diff=0,
        part=part,
        iterations=4,
        per_iteration=True,
    )


def test_mlv2_batch_takes_four_row_blocks(tmp_path):
    """Rows in whole groups of four 8-row microtiles take dense_block4x2.cpp on AIE-MLv2, split by columns or by rows,
    but for a ReLU over a K slice of 16 (`d1`); other rows, and AIE-ML, keep the 2x2 kernel rather than pad."""
    ctx = lower(_mlp(rows=32), tmp_path / 'block4x2', SPLIT, part=MLV2_PART)
    assert {inst.name: inst.config.row_blocks for inst in ctx.ir.execution} == {'d0_aie': 4, 'd1_aie': 2, 'd2_aie': 4}

    row_split = {'d0': {'parallelism': {'cas_num': 2, 'contract': 'outer'}}}
    ctx = lower(_mlp(rows=64), tmp_path / 'outer', row_split, part=MLV2_PART)
    assert ctx.ir.execution.get('d0_aie').config.row_blocks == 4

    for rows, part in ((16, MLV2_PART), (32, PART)):
        ctx = lower(_mlp(rows=rows), tmp_path / f'rows{rows}_{part}', SPLIT, part=part)
        assert {inst.config.row_blocks for inst in ctx.ir.execution} == {2}


@pytest.mark.requires_vitis
def test_mlv2_four_row_blocks_match_onnx(tmp_path):
    """dense_block4x2.cpp as a single kernel and as first, middle and last of a cascade, with and without bias and
    ReLU."""
    feeds = np.random.default_rng(9).integers(-60, 60, size=(2, 32, K), dtype=np.int8)
    assert_x86_matches_onnx(
        _mlp(rows=32),
        {'x_q': feeds},
        SPLIT,
        tmp_path,
        frac=3,
        max_code_diff=0,
        part=MLV2_PART,
        iterations=2,
        per_iteration=True,
    )


NARROW_K = {'microtiling': {'microtile_m': 4, 'microtile_k': 4, 'microtile_n': 8}}


def _narrow_k(rows=(1, 4)):
    """Per row count, int16 Dense ops `a<rows>` (40 -> 48, a ReLU) then `b<rows>` (48 -> 16, in a chain of two, int8
    out): at K=4 under N=8 their input slices, 40 and 24, are multiples of 2K but not of 2N."""
    rng = np.random.default_rng(5)
    inits, nodes, inputs, outputs = [*_qparams('x', 10, TensorProto.INT16)], [], [], []
    for r in rows:
        inputs.append((f'x{r}_q', TensorProto.INT16, [r, 40]))
        nodes.append(helper.make_node('DequantizeLinear', [f'x{r}_q', 'x_scale', 'x_zp'], [f'x{r}']))
        src = f'x{r}'
        for name, (k, n), out in ((f'a{r}', (40, 48), (10, TensorProto.INT16)), (f'b{r}', (48, 16), (4,))):
            inits += [numpy_helper.from_array(rng.integers(-8, 8, size=(k, n), dtype=np.int16), f'{name}_w_q')]
            inits += [*_qparams(f'{name}_w', 6, TensorProto.INT16), *_qparams(f'{name}o', *out)]
            nodes.append(
                helper.make_node('DequantizeLinear', [f'{name}_w_q', f'{name}_w_scale', f'{name}_w_zp'], [f'{name}_w'])
            )
            nodes.append(helper.make_node('MatMul', [src, f'{name}_w'], [f'{name}_mm'], name=name))
            pre_q = f'{name}_mm'
            if name[0] == 'a':
                nodes.append(helper.make_node('Relu', [pre_q], [f'{name}_relu'], name=f'{name}_relu'))
                pre_q = f'{name}_relu'
            src = f'y{r}' if name[0] == 'b' else f'{name}_out'
            qdq(nodes, pre_q, src, f'{name}o')
        outputs.append((f'y{r}', TensorProto.FLOAT, [r, 16]))
    return make_model('dense_narrow_k', nodes=nodes, inputs=inputs, outputs=outputs, initializers=inits, opset=21)


@pytest.mark.requires_vitis
@pytest.mark.parametrize('part', [PART, MLV2_PART], ids=['aie-ml', 'aie-mlv2'])
def test_an_input_slice_of_whole_k_step_pairs_matches_onnx_where_k_is_under_n(tmp_path, part):
    """The vector and two-row kernels take any slice of whole pairs of K steps, though N is wider (AIE1 has no such
    microtile for a precision its Dense takes)."""
    chain = {'parallelism': {'cas_num': 1, 'cas_length': 2}}
    directives = {op: NARROW_K for op in ('a1', 'a4')} | {op: {**NARROW_K, **chain} for op in ('b1', 'b4')}
    ctx = lower(_narrow_k(), tmp_path / 'lowered', directives, part=part)
    tiles = {(c.microtiling.microtile_k, c.microtiling.microtile_n) for c in (i.config for i in ctx.ir.execution)}
    assert tiles == {(4, 8)}
    rng = np.random.default_rng(3)
    feeds = {f'x{r}_q': rng.integers(-2048, 2048, size=(2, r, 40), dtype=np.int16) for r in (1, 4)}
    assert_x86_matches_onnx(
        _narrow_k(), feeds, directives, tmp_path, frac=4, max_code_diff=0, part=part, iterations=2, per_iteration=True
    )


@pytest.mark.requires_vitis
@pytest.mark.parametrize('part', PARTS.values(), ids=PARTS.keys())
def test_the_trace_times_each_op_on_every_generation(tmp_path, part):
    """aiesim's event trace, beside its profile, yields the first sample's timeline: each op after its producer, all
    before the output."""
    from aie4ml.frontends.onnx import from_onnx
    from aie4ml.report import report

    model = from_onnx(
        _mlp(),
        {'Part': part, 'AIEConfig': {'Iterations': 2}, 'LayerDirectives': SPLIT},
        output_dir=tmp_path / 'proj',
        project_name='proj',
    )
    model.build('all')
    x = np.random.default_rng(1).integers(-128, 128, (2, 1, K)).astype(np.int8)
    model.predict({'x_q': x}, simulator='aie', quantize_in=False, aie_trace=True)
    assert list((tmp_path / 'proj' / 'aiesimulator_output').glob('profile_funct_*.txt'))
    rep = report(tmp_path / 'proj')
    timeline = {row['op']: row for row in rep['timeline']}
    assert timeline, 'no timeline from the trace'
    starts = [timeline[op]['start_cc'] for op in ('d0_aie', 'd1_aie', 'd2_aie') if op in timeline]
    assert starts == sorted(starts) and all(row['wait_cc'] >= 0 for row in timeline.values())
    assert max(row['end_cc'] for row in timeline.values()) <= rep['latency']['latency_cc']
