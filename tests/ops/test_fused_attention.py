"""One head's Q·Kᵀ -> Softmax -> ·V fused into the attention op. Its oracle is its own integer arithmetic: it divides
once where the QDQ graph rounds every probability, so against the graph it stays within a code or two."""

from __future__ import annotations

import json

import numpy as np
import onnx
import pytest
from aie4ml import design_directives, from_onnx
from aie4ml.errors import ConfigRefused
from aie4ml.ir.graph import input_tensor_for_role
from aie4ml.op_impls.families.attention.common import RECIP_TABLE, THETA_SHIFT
from aie4ml.passes import choose_parallelism
from helpers import (
    TensorProto,
    config_of,
    direct_edges,
    dq,
    helper,
    lower,
    make_model,
    memtiles,
    numpy_helper,
    onnx_session,
    parallelism,
    qdq,
    qparams,
)

AIE_ML = 'xilinx_vek280_base_202610_1'
AIE_MLV2 = 'xc2ve3858-ssva2112-2MP-e-S'
FEATURES, QKV_FRAC, OUT_FRAC = 16, 4, 5
BIAS_FRAC = {8: 2, 16: 6}  # U's fixed point, by its width


def _dense(nodes, inits, x, name, head_dim, seed, features=FEATURES):
    w = f'{name}_w'
    dq(nodes, f'{w}_q', w, w)
    nodes.append(helper.make_node('MatMul', [x, w], [f'{name}_mm'], name=name))
    qdq(nodes, f'{name}_mm', name, f'{name}o')
    weights = np.random.default_rng(seed).integers(-3, 4, size=(features, head_dim), dtype=np.int8)
    inits += [*qparams(w), *qparams(f'{name}o', frac=QKV_FRAC), numpy_helper.from_array(weights, f'{w}_q')]


def _head(tokens: int, head_dim: int, exported: bool = False, features: int = FEATURES, bias: int = 0):
    """x -> Q, K, V Dense -> Q·Kᵀ (int8, 2^-3) -> Softmax (uint8, 2^-8) -> ·V (int8, 2^-5). exported: as PyTorch
    exports it ((T, 1, D) tensors, Q / sqrt(head_dim) requantized, scores unquantized); bias: the bits of a bias U
    (input u_q) added to the exact scores, their sum quantized as the logits (exported: neither)."""
    nodes = []
    inits = [*qparams('x'), *qparams('so', frac=3), *qparams('po', frac=8, unsigned=True)]
    inits += qparams('co', frac=OUT_FRAC)
    dq(nodes, 'x_q', 'x', 'x')
    if bias:
        u_type = TensorProto.INT16 if bias == 16 else TensorProto.INT8
        inits += [
            helper.make_tensor('u_scale', TensorProto.FLOAT, [], [float(2.0 ** -BIAS_FRAC[bias])]),
            helper.make_tensor('u_zp', u_type, [], [0]),
        ]
        dq(nodes, 'u_q', 'u', 'u')
    x = 'x'
    if exported:
        nodes.append(helper.make_node('Transpose', ['x'], ['x_seq'], perm=[1, 0, 2], name='to_seq'))
        x = 'x_seq'
    for seed, name in enumerate('qkv', 1):
        _dense(nodes, inits, x, name, head_dim, seed, features)
    lhs, k_t, v = 'q', 'k_t', 'v'
    if exported:
        inits += [*qparams('qs', frac=6), numpy_helper.from_array(np.float32(np.sqrt(head_dim)), 'root')]
        nodes.append(helper.make_node('Div', ['q', 'root'], ['q_div'], name='q_scale'))
        qdq(nodes, 'q_div', 'q_s', 'qs')
        nodes.append(helper.make_node('Transpose', ['q_s'], ['q_b'], perm=[1, 0, 2], name='q_b'))
        nodes.append(helper.make_node('Transpose', ['k'], ['k_t'], perm=[1, 2, 0], name='k_t'))
        nodes.append(helper.make_node('Transpose', ['v'], ['v_b'], perm=[1, 0, 2], name='v_b'))
        lhs, v = 'q_b', 'v_b'
        nodes.append(helper.make_node('MatMul', [lhs, k_t], ['s_mm' if bias else 's'], name='scores'))
        if bias:
            nodes.append(helper.make_node('Add', ['s_mm', 'u'], ['s'], name='biased'))
    else:
        nodes.append(helper.make_node('Transpose', ['k'], ['k_t'], perm=[1, 0], name='k_t'))
        nodes.append(helper.make_node('MatMul', [lhs, k_t], ['scores_mm'], name='scores'))
        if bias:
            nodes.append(helper.make_node('Add', ['scores_mm', 'u'], ['biased_sum'], name='biased'))
        qdq(nodes, 'biased_sum' if bias else 'scores_mm', 's', 'so')
    nodes.append(helper.make_node('Softmax', ['s'], ['p_sm'], name='attn', axis=-1))
    qdq(nodes, 'p_sm', 'p', 'po')
    nodes.append(helper.make_node('MatMul', ['p', v], ['ctx_mm'], name='ctx'))
    qdq(nodes, 'ctx_mm', 'c', 'co')
    batch = [1] if exported else []
    inputs = [('x_q', TensorProto.INT8, [*batch, tokens, features])]
    inputs += [('u_q', u_type, [*batch, tokens, tokens])] if bias else []
    return make_model(
        'fused_attention_head',
        nodes=nodes,
        inputs=inputs,
        outputs=[('c', TensorProto.FLOAT, [*batch, tokens, head_dim])],
        initializers=inits,
        opset=21 if bias == 16 else 17,  # an int16 DequantizeLinear
    )


def _srs(x, shift, lo, hi):
    """Shift right rounding half to even, then saturate: the AIE's srs."""
    x = np.asarray(x, np.int64)
    q = x >> shift
    r = x - (q << shift)
    if shift:
        q += (r > 1 << (shift - 1)) | ((r == 1 << (shift - 1)) & (q & 1 == 1))
    return np.clip(q, lo, hi)


def _oracle(q, k, v, cfg, u=None):
    """The kernel's arithmetic: logits from the products and the bias at their fixed point (int8, or int16 with the
    gaps saturated to the table), unnormalised uint8 exp, one division per output."""
    bits = 16 if cfg.logits16 else 8
    products = q @ k.T + (0 if u is None else np.asarray(u, np.int64) << cfg.bias_shift)
    s = _srs(products, cfg.score_shift, -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    p = np.asarray(cfg.exp_table)[np.minimum(s.max(-1, keepdims=True) - s, 255)]
    sums, theta = p.sum(-1), _srs(p @ v, THETA_SHIFT, -(2**15), 2**15 - 1)
    n, pow2 = sums.copy(), np.ones_like(sums)
    for shift in (4, 2, 1):
        small = n < 1 << (15 - shift)
        n, pow2 = np.where(small, n << shift, n), np.where(small, pow2 << shift, pow2)
    y = np.asarray(RECIP_TABLE)[_srs(n - 2**14, 6, 0, 255)]
    t = np.clip(theta * pow2[:, None], -(2**15), 2**15 - 1)
    return _srs(t * y[:, None], cfg.out_shift, -128, 127)


def _onnx(model, feeds, names):
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.extend(helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in names[1:])
    sess = onnx_session(probe)
    return dict(zip(names, sess.run(names, feeds)))


PAIRS, SINGLES = {'attn': parallelism(2, cas_length=2)}, {'attn': parallelism(4)}
# a directed Dense: Q, K and V handed over, no projection fusing
HANDED_OVER_SINGLES = {'q': parallelism(4, contract='outer'), **SINGLES}
HANDED_OVER_PAIRS = {'v': parallelism(1), **PAIRS}
# (part, tokens, head dimension, directives[, exported[, bias bits]])
CASES = {
    'aie-ml-exported-pair': (AIE_ML, 32, 32, PAIRS, True),
    'aie-mlv2-single': (AIE_MLV2, 32, 16, SINGLES),
    'aie-mlv2-pair': (AIE_MLV2, 32, 16, PAIRS),
    'aie-ml-padded-head-dim': (AIE_ML, 32, 8, HANDED_OVER_SINGLES),
    'aie-ml-bias8-pair': (AIE_ML, 32, 16, PAIRS, False, 8),
    'aie-mlv2-bias16-single': (AIE_MLV2, 32, 16, SINGLES, False, 16),
    'aie-ml-bias16-handed-over-single': (AIE_ML, 32, 16, HANDED_OVER_SINGLES, False, 16),
    # 1/sqrt(16): a power-of-two score scale, which the bias aligns to
    'aie-ml-bias8-exported-handed-over-pair': (AIE_ML, 32, 16, HANDED_OVER_PAIRS, True, 8),
}


def _model(case):
    """A case's head, its part and directives, and its bias's bits (0: none)."""
    part, tokens, head_dim, directives, *model = CASES[case]
    exported, bias = (model + [False, 0])[:2]
    return _head(tokens, head_dim, exported, bias=bias), part, directives, bias


@pytest.mark.parametrize('case', CASES)
def test_the_head_fuses_into_one_op(case, tmp_path):
    """Its projections too, where no Dense is directed, and its bias's Add."""
    model, part, directives, bias = _model(case)
    ctx = lower(model, tmp_path, directives, part=part)
    projections = [] if set(directives) == {'attn'} else ['dense', 'dense', 'dense']
    assert [n.op_type for n in ctx.ir.logical.nodes] == [*projections, 'attention']
    par = config_of(ctx, 'attn_aie').parallelism
    assert (par.cas_num, par.cas_length) == tuple(directives['attn']['parallelism'].values())
    inst = ctx.ir.execution.get('attn_aie')
    if not projections:  # x in two halves of its columns for the chains' first tiles, then for their last
        halves = inst.ports.inputs[input_tensor_for_role(inst.node, 'x').name].endpoints
        assert [len(tiles) for tiles in halves] == [par.cas_num] * (2 * par.cas_length)
    if bias:  # a chain's rows of U to its first tile
        assert inst.config.bias_bits == bias and '.bias.' in inst.variant.variant_id
        assert len(inst.ports.inputs[input_tensor_for_role(inst.node, 'bias').name].endpoints) == par.cas_num


def test_a_rerun_keeps_the_directives_set_on_an_absorbed_head(tmp_path):
    """The search reruns from the graph before it absorbed the projections, with the head's directives as set since."""
    config = {'Part': AIE_ML, 'AIEConfig': {'Iterations': 1}, 'LayerDirectives': PAIRS}
    model = from_onnx(_head(32, 16), config, output_dir=tmp_path, project_name='proj').run_pipeline()
    head = next(node for node in model.context.ir.logical if node.op_type == 'attention')
    head.directives = SINGLES['attn']
    model.run_pipeline()
    par = config_of(model.context, 'attn_aie').parallelism
    assert (par.cas_num, par.cas_length) == (4, 1)


def test_the_graph_as_given_and_with_its_projections_absorbed_build_in_one_order(tmp_path, monkeypatch):
    """The designs of both graphs are built in the order of their bounds, whichever graph each is of, and counted
    together."""
    bounds, build = [], choose_parallelism._Search.build

    def record(self, bound, picks, best):
        bounds.append(self.rank(bound))
        return build(self, bound, picks, best)

    monkeypatch.setattr(choose_parallelism._Search, 'build', record)
    ctx = lower(_head(32, 16), tmp_path, part=AIE_ML, aie_config={'Optimize': 'latency'})
    assert ctx.ir.optimizer['rewrites'] == ['absorb_projections']
    assert bounds == sorted(bounds) and ctx.ir.optimizer['designs_tried'] == len(bounds)


def test_a_dense_padded_head_dimension_hands_over_directly(tmp_path):
    """Q split like the queries: the Dense's microtiles and its head dimension padded to 16 columns are read in its
    memory, the zero columns as more of the head dimension."""
    ctx = lower(_head(32, 8), tmp_path, CASES['aie-ml-padded-head-dim'][3], part=AIE_ML)
    inst = ctx.ir.execution.get('attn_aie')
    q = input_tensor_for_role(inst.node, 'q').name
    rows = ctx.ir.execution.get('q_aie').config.microtiling.microtile_m
    assert inst.config.columns == 16 and inst.config.io_views[q].microtile.outer == rows
    assert ('q_aie', 'attn_aie') in direct_edges(ctx) and q not in memtiles(ctx)


def test_a_chain_is_one_tile_or_two(tmp_path):
    with pytest.raises(ConfigRefused, match='a chain is one tile or two'):
        lower(_head(32, 16), tmp_path, {'attn': parallelism(1, cas_length=3)}, part=AIE_ML)


def test_a_lone_tile_past_a_bank_is_refused_and_a_pair_fits(tmp_path):
    """128 keys and values of head dimension 64 handed over fill a 16 KB bank before a lone tile's output; a pair keeps
    the keys on one tile, the values and output on the other."""
    handed_over = {'v': parallelism(1)}  # a directed Dense: no projection fuses
    with pytest.raises(ConfigRefused, match='B of buffers'):
        lower(_head(128, 64), tmp_path / 'one', {**handed_over, 'attn': parallelism(8)}, part=AIE_ML)
    lower(_head(128, 64), tmp_path / 'two', {**handed_over, 'attn': parallelism(8, cas_length=2)}, part=AIE_ML)


@pytest.mark.parametrize('queries, refused', [(64, True), (32, False)])
def test_a_chains_queries_and_their_bias_share_a_bank(tmp_path, queries, refused):
    """A chain's first tile reads its rows of Q and of the bias from one bank: 64 rows of 48 columns and of a 128-token
    int16 bias overflow 16 KB, which Vitis's placer fails without saying why; 32 rows fit."""
    from aie4ml.cost.variants import DESCRIPTORS
    from aie4ml.op_impls.registry import get_op_impl_registry

    variant = next(v for v in get_op_impl_registry().candidates('attention') if v.variant_id == 'attention.bias.i8.v1')
    point = dict(tokens=128, queries=queries, head_dim=48, model_dim=16, bias=16, logits=8, microtile_rows=8)
    model, directives, _ = DESCRIPTORS['attention'].space.build('attn', point, 1, variant)
    if refused:
        with pytest.raises(ConfigRefused, match='B of queries and bias in a bank of 16384'):
            lower(model, tmp_path, directives, part=AIE_ML)
    else:
        lower(model, tmp_path, directives, part=AIE_ML)


def test_a_lone_tile_spilling_past_its_stack_leaves_the_projections_and_a_pair_takes_them(tmp_path):
    """Projected, 64 keys and values of head dimension 64 leave a lone tile 5 KB of stack beside their scratch, under
    the 8 KB it spills: Dense ops project them; a pair keeps the keys on one tile, the values on the other."""
    head = _head(64, 64, features=64)
    ctx = lower(head, tmp_path / 'one', {'attn': parallelism(8)}, part=AIE_ML)
    assert [n.op_type for n in ctx.ir.logical.nodes] == ['dense', 'dense', 'dense', 'attention']
    ctx = lower(head, tmp_path / 'two', {'attn': parallelism(8, cas_length=2)}, part=AIE_ML)
    assert [n.op_type for n in ctx.ir.logical.nodes] == ['attention']


@pytest.mark.parametrize(('part', 'tokens', 'head_dim'), [(AIE_ML, 128, 64), (AIE_ML, 128, 80), (AIE_MLV2, 64, 64)])
def test_a_head_spilling_past_a_pairs_stack_keeps_its_projections(tmp_path, part, tokens, head_dim):
    """Even a pair's first tile has too little stack to project them: the Dense ops stay, and the attention reads
    their Q, K and V."""
    ctx = lower(_head(tokens, head_dim, features=64), tmp_path, {}, part=part)
    assert [n.op_type for n in ctx.ir.logical.nodes] == ['dense', 'dense', 'dense', 'attention']


def test_x_reaches_eight_tiles_from_its_plios_directly(tmp_path):
    """x's halves, panels of 8 columns a DMA walks at once, each broadcast from a PLIO to 4 chains of 2: no memory
    tile, and no refusal (two PLIOs' broadcasts deliver exactly, unlike two kernels')."""
    ctx = lower(_head(32, 8, features=64), tmp_path, {'attn': parallelism(4, cas_length=2)}, part=AIE_ML)
    assert 'x_q' not in memtiles(ctx)


def test_k_and_v_broadcast_to_more_than_four_common_chains_are_refused(tmp_path):
    with pytest.raises(ConfigRefused, match='common tiles'):
        directives = {'q': parallelism(8, contract='outer'), 'k': parallelism(1), 'v': parallelism(1)}
        lower(_head(64, 16), tmp_path, {**directives, 'attn': parallelism(8)}, part=AIE_ML)


@pytest.mark.requires_vitis
@pytest.mark.parametrize('case', CASES)
def test_x86_matches_the_kernels_arithmetic(case, tmp_path):
    model, part, directives, bias = _model(case)
    tokens, head_dim, exported = CASES[case][1], CASES[case][2], len(CASES[case]) > 4 and CASES[case][4]
    batch = (1,) if exported else ()  # an exported head's input is batch-first
    rng = np.random.default_rng(5)
    feeds = {'x_q': rng.integers(-40, 40, size=(*batch, tokens, FEATURES), dtype=np.int8)}
    if bias:  # within the logits' range at the bias's fixed point
        span = 2 ** (BIAS_FRAC[bias] + 1)
        u = rng.integers(-span, span, size=(*batch, tokens, tokens))
        feeds['u_q'] = u.astype(np.int16 if bias == 16 else np.int8)
    aie_model = from_onnx(
        model,
        {'Part': part, 'AIEConfig': {'Iterations': 1}, 'LayerDirectives': directives},
        output_dir=tmp_path / 'proj',
        project_name='proj',
    )
    aie_model.compile()
    got = np.asarray(aie_model.predict(feeds, simulator='x86', quantize_in=False, dequantize_out=False), np.int64)

    ref = _onnx(model, feeds, ['c', 'q', 'k', 'v'])
    q, k, v = (np.rint(ref[n] * 2**QKV_FRAC).astype(np.int64).reshape(tokens, head_dim) for n in 'qkv')
    u = feeds['u_q'].reshape(tokens, tokens) if bias else None
    want = _oracle(q, k, v, config_of(aie_model.context, 'attn_aie'), u)
    assert got.shape == ref['c'].shape
    np.testing.assert_array_equal(got.reshape(want.shape), want)
    graph = np.clip(np.rint(ref['c'] * 2**OUT_FRAC), -128, 127).reshape(want.shape)
    assert np.abs(want - graph).max() <= 2


def _heads(scales, tokens: int = 32, head_dim: int = 16):
    """Two heads of one x, each at fixed points of its own, as a model exported head by head quantizes them --
    `scales` per head: (Q, K and V's fraction bits, the logits', the output's) -- concatenated at OUT_FRAC into the
    output projection."""
    nodes, inits = [], [*qparams('x'), *qparams('cato', frac=OUT_FRAC), *qparams('wo'), *qparams('yo', frac=2)]
    dq(nodes, 'x_q', 'x', 'x')
    for h, (qkv, logits, out) in enumerate(scales):
        for seed, role in enumerate('qkv', 1 + 3 * h):
            name = f'h{h}{role}'
            dq(nodes, f'{name}_w_q', f'{name}_w', f'{name}_w')
            nodes.append(helper.make_node('MatMul', ['x', f'{name}_w'], [f'{name}_mm'], name=name))
            qdq(nodes, f'{name}_mm', name, f'{name}o')
            weights = np.random.default_rng(seed).integers(-3, 4, size=(FEATURES, head_dim), dtype=np.int8)
            inits += [*qparams(f'{name}_w'), *qparams(f'{name}o', frac=qkv)]
            inits.append(numpy_helper.from_array(weights, f'{name}_w_q'))
        nodes.append(helper.make_node('Transpose', [f'h{h}k'], [f'h{h}k_t'], perm=[1, 0], name=f'k_t{h}'))
        nodes.append(helper.make_node('MatMul', [f'h{h}q', f'h{h}k_t'], [f'h{h}s_mm'], name=f'scores{h}'))
        qdq(nodes, f'h{h}s_mm', f'h{h}s', f'h{h}so')
        nodes.append(helper.make_node('Softmax', [f'h{h}s'], [f'h{h}p_sm'], name=f'attn{h}', axis=-1))
        qdq(nodes, f'h{h}p_sm', f'h{h}p', f'h{h}po')
        nodes.append(helper.make_node('MatMul', [f'h{h}p', f'h{h}v'], [f'h{h}c_mm'], name=f'ctx{h}'))
        qdq(nodes, f'h{h}c_mm', f'h{h}c', f'h{h}co')
        inits += [*qparams(f'h{h}so', frac=logits), *qparams(f'h{h}po', frac=8, unsigned=True)]
        inits += qparams(f'h{h}co', frac=out)
    nodes.append(helper.make_node('Concat', ['h0c', 'h1c'], ['cat_f'], name='merge', axis=-1))
    qdq(nodes, 'cat_f', 'cat', 'cato')
    weights = np.random.default_rng(9).integers(-2, 3, size=(2 * head_dim, FEATURES), dtype=np.int8)
    inits.append(numpy_helper.from_array(weights, 'wo_q'))
    dq(nodes, 'wo_q', 'wo', 'wo')
    nodes.append(helper.make_node('MatMul', ['cat', 'wo'], ['y_mm'], name='out'))
    qdq(nodes, 'y_mm', 'y', 'yo')
    return make_model(
        'heads_apart',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [tokens, FEATURES])],
        outputs=[('y', TensorProto.FLOAT, [tokens, FEATURES])],
        initializers=inits,
    )


@pytest.mark.requires_vitis
def test_heads_quantized_apart_each_compute_at_their_own_fixed_points(tmp_path):
    """Each head is its own op, its shifts its own scales': x86 within a code or two of the graph."""
    model = _heads(((4, 3, OUT_FRAC), (2, 1, OUT_FRAC)))
    aie_model = from_onnx(model, {'Part': AIE_MLV2, 'AIEConfig': {'Iterations': 1}}, output_dir=tmp_path / 'proj')
    aie_model.compile()
    ops = [n.op_type for n in aie_model.context.ir.logical if not n.is_folded_view]
    assert ops == ['attention', 'attention', 'dense']
    heads = [config_of(aie_model.context, f'attn{h}_aie') for h in range(2)]
    assert heads[0].projection_shifts != heads[1].projection_shifts
    assert (heads[0].score_shift, heads[0].out_shift) != (heads[1].score_shift, heads[1].out_shift)
    feeds = {'x_q': np.random.default_rng(5).integers(-40, 40, size=(32, FEATURES), dtype=np.int8)}
    got = np.asarray(aie_model.predict(feeds, simulator='x86', quantize_in=False, dequantize_out=False), np.int64)
    want = np.clip(np.rint(onnx_session(model).run(None, feeds)[0] * 2**2), -128, 127).astype(np.int64)
    assert np.abs(got.reshape(want.shape) - want).max() <= 2


def test_heads_merged_from_outputs_quantized_apart_are_refused(tmp_path):
    """The merge of the heads reads one precision: heads whose outputs are quantized apart are refused."""
    with pytest.raises(ValueError, match='identical precision contracts'):
        lower(_heads(((4, 3, 6), (2, 2, 4))), tmp_path, part=AIE_MLV2)


def test_a_recorded_head_is_built_again_place_for_place(tmp_path):
    """design_directives pins the fused head's place too, which leaves it fused: a Softmax's placement is the op's."""
    config = {'Part': AIE_MLV2, 'AIEConfig': {'Iterations': 1}}
    first = from_onnx(_head(32, 16, bias=8), config, output_dir=tmp_path / 'first', project_name='proj')
    first.write()
    recorded = tmp_path / 'first' / 'aie_pipeline.json'
    pinned = {**config, 'LayerDirectives': design_directives(recorded)}
    assert 'placement' in pinned['LayerDirectives']['attn']
    again = from_onnx(_head(32, 16, bias=8), pinned, output_dir=tmp_path / 'again', project_name='proj')
    again.write()
    assert [n.op_type for n in again.context.ir.logical.nodes] == [n.op_type for n in first.context.ir.logical.nodes]
    replayed = tmp_path / 'again' / 'aie_pipeline.json'
    first_places, places = (json.loads(path.read_text())['physical']['placements'] for path in (recorded, replayed))
    assert first_places == places
