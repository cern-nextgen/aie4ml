"""The whole-graph parallelism search (AIEConfig `Optimize`): what it chooses, what it counts, and what it refuses."""

from __future__ import annotations

import itertools
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from aie4ml.aie_config import EFFORT, configured
from aie4ml.errors import ConfigRefused
from aie4ml.frontends.onnx import from_onnx
from aie4ml.op_impls import get_family_resolver_registry
from aie4ml.op_impls.families.conv2d.conv2d import Conv2dOpImplVariant
from aie4ml.passes import choose_parallelism, placement
from aie4ml.passes.base import run_aie_passes
from aie4ml.passes.ranking import MODES, UNTAKEN, Trade
from aie4ml.passes.resolve import logical_values, resolve_instance
from aie4ml.passes.transport.collect import TransportCollector
from aie4ml.passes.transport.legality import direct_pairing
from frontends.test_onnx_aie1 import _dense_model, _normalization_chain_model
from frontends.test_onnx_aie1_views import _concat_model, _split_model
from helpers import (
    PART,
    TensorProto,
    assert_aie_matches_onnx,
    dq,
    helper,
    lower,
    make_model,
    memtiles,
    numpy_helper,
    qdq,
    qparams,
)
from ops.test_attention import _dense as _sized_dense
from ops.test_conv2d import AIE1_PART, MLV2_PART, H, W, _conv, _start, _strided_chain_model

PARTS = {'aie1': AIE1_PART, 'aie-ml': PART, 'aie-mlv2': MLV2_PART}


def _wide_model():
    """1x1 8->16, 3x3 16->64 and 1x1 64->8: the 3x3's 9 KB of weights overflow AIE1's 8 KB bank, and however it
    splits, a neighbour must match it for the hand-over to stay direct."""
    nodes: list = []
    inits: list = []
    _start(nodes, inits)
    _conv(nodes, inits, 'x_nchw', 'a0', 'c0', 8, 16, 1, pad=0, relu=True, seed=1)
    _conv(nodes, inits, 'a0', 'a1', 'c1', 16, 64, 3, pad=1, relu=True, seed=2)
    _conv(nodes, inits, 'a1', 'a2', 'c2', 64, 8, 1, pad=0, relu=False, seed=3)
    nodes.append(helper.make_node('Transpose', ['a2'], ['y'], perm=[0, 2, 3, 1], name='to_nhwc'))
    return make_model(
        'wide',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [1, H, W, 8])],
        outputs=[('y', TensorProto.FLOAT, [1, H, W, 8])],
        initializers=inits,
    )


def _branch_model():
    """One kernel's frame read by two convs, each ending at its own graph output."""
    nodes: list = []
    inits: list = []
    _start(nodes, inits)
    _conv(nodes, inits, 'x_nchw', 'a0', 'c0', 8, 16, 1, pad=0, relu=True, seed=1)
    for i in (1, 2):
        _conv(nodes, inits, 'a0', f'a{i}', f'c{i}', 16, 8, 3, pad=1, relu=True, seed=1 + i)
        nodes.append(helper.make_node('Transpose', [f'a{i}'], [f'y{i}'], perm=[0, 2, 3, 1], name=f'y{i}_nhwc'))
    return make_model(
        'branch',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [1, H, W, 8])],
        outputs=[(f'y{i}', TensorProto.FLOAT, [1, H, W, 8]) for i in (1, 2)],
        initializers=inits,
    )


def _feature_concat_model(tokens=16):
    """Two Dense layers of one input, concatenated along the features into a Dense reading 32."""
    nodes: list = []
    inits: list = [*qparams('x')]
    dq(nodes, 'x_q', 'x', 'x')
    a, b = (_sized_dense(nodes, inits, 'x', name, 16, 16, seed, 4) for name, seed in (('a', 1), ('b', 2)))
    nodes.append(helper.make_node('Concat', [a, b], ['joined'], name='concat', axis=1))
    tail = _sized_dense(nodes, inits, 'joined', 'tail', 32, 16, 3, 4)
    return make_model(
        'feature_concat',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [tokens, 16])],
        outputs=[(tail, TensorProto.FLOAT, [tokens, 16])],
        initializers=inits,
    )


def _placed_tiles(ctx) -> int:
    return sum(inst.config.parallelism.tiles for inst in ctx.ir.execution)


def _splits(ctx) -> dict:
    return {inst.name: inst.config.parallelism for inst in ctx.ir.execution}


def test_resource_splits_only_what_does_not_fit_and_keeps_every_edge_direct(tmp_path):
    ctx = lower(_wide_model(), tmp_path, part=AIE1_PART, aie_config={'Optimize': 'resource'})
    chosen = ctx.ir.optimizer
    # The 3x3 cascades over two tiles and the 1x1 before it matches the split: every hand-over shares a buffer,
    # where splitting the 3x3's output channels would copy the 1x1's output to both chains.
    assert (chosen['tiles'], chosen['memtile_legs']) == (5, 0) == (_placed_tiles(ctx), 0)
    assert {name: (p.cas_num, p.cas_length) for name, p in _splits(ctx).items()} == {
        'c0_aie': (2, 1),
        'c1_aie': (1, 2),
        'c2_aie': (1, 1),
    }
    # Where everything fits, one tile per layer.
    ctx = lower(_wide_model(), tmp_path / 'ml', part=PART, aie_config={'Optimize': 'resource'})
    assert ctx.ir.optimizer['tiles'] == 3


@pytest.mark.parametrize('part', PARTS.values(), ids=PARTS.keys())
def test_throughput_splits_the_busiest_layers_within_max_tiles(tmp_path, part):
    base = lower(_wide_model(), tmp_path / 'base', part=part, aie_config={'Optimize': 'resource'})
    ctx = lower(_wide_model(), tmp_path, part=part, aie_config={'Optimize': 'throughput', 'MaxTiles': 8})
    chosen = ctx.ir.optimizer
    busiest = max(inst.variant.work(inst.node, inst.config) for inst in base.ir.execution)
    assert max(inst.variant.work(inst.node, inst.config) for inst in ctx.ir.execution) < busiest
    assert chosen['tiles'] == _placed_tiles(ctx) <= 8 and chosen['memtile_legs'] == 0
    schedule = {node.name: node.schedule['parallelism'] for node in ctx.ir.logical if 'parallelism' in node.schedule}
    assert schedule == {name: vars(p) for name, p in _splits(ctx).items()}


@pytest.mark.parametrize('part', PARTS.values(), ids=PARTS.keys())
def test_a_frame_read_twice_is_placed_and_verified(tmp_path, part):
    """A branch keeps two readers of one frame in the search state at once; the design still places and verifies."""
    ctx = lower(_branch_model(), tmp_path, part=part, aie_config={'Optimize': 'throughput', 'MaxTiles': 6})
    assert ctx.ir.optimizer['tiles'] == _placed_tiles(ctx) <= 6
    assert {node.name for node in ctx.ir.logical if 'parallelism' in node.schedule} == {'c0_aie', 'c1_aie', 'c2_aie'}


@pytest.mark.parametrize('part', [AIE1_PART, PART], ids=['aie1', 'aie-ml'])
def test_layout_conversions_count_toward_max_tiles(tmp_path, part):
    """A stride-2 conv reading a kernel's frame adds a retiler kernel, which the budget counts, and whose legs are
    decided as transport decides them (AIE1 has no memory tile to fall back on)."""
    ctx = lower(_strided_chain_model(), tmp_path, part=part, aie_config={'Optimize': 'resource'})
    kernels = {inst.name for inst in ctx.ir.execution}
    assert len(kernels) == 3  # first, the retiler, second
    assert ctx.ir.optimizer['tiles'] == _placed_tiles(ctx) == 3
    with pytest.raises(ConfigRefused, match='no design resolves within the tile budget: every design takes at least 3'):
        lower(_strided_chain_model(), tmp_path / 'tight', part=PART, aie_config={'Optimize': 'resource', 'MaxTiles': 2})


def test_every_leg_is_decided_as_transport_decides_it(tmp_path):
    """Boundary and kernel legs through a memory tile are counted as the built plan routes them -- row chains read
    through a concat too, which no ordered merge may gather -- and a split view steers its producer to ports whose
    slices it can read without a directive."""
    ctx = lower(_normalization_chain_model(), tmp_path / 'norm', part=MLV2_PART)
    assert ctx.ir.optimizer['memtile_legs'] == len(memtiles(ctx)) == 1  # the sum re-staged between two kernels
    directives = {
        'a': {'parallelism': {'cas_num': 2, 'cas_length': 1, 'contract': 'outer'}},
        'tail': {'parallelism': {'cas_num': 1, 'cas_length': 2, 'contract': 'inner'}},
    }
    ctx = lower(_feature_concat_model(), tmp_path / 'concat', directives, part=MLV2_PART)
    assert ctx.ir.optimizer['memtile_legs'] == len(memtiles(ctx)) == 1 and not ctx.ir.physical.plan['merges']
    ctx = lower(_split_model(), tmp_path / 'split', part=AIE1_PART, aie_config={'Optimize': 'resource'})
    assert _splits(ctx)['root_aie'].contract == 'outer' and _splits(ctx)['root_aie'].cas_num == 2


def test_a_rerun_searches_afresh_and_leaves_the_directives_as_given(tmp_path):
    model = from_onnx(
        _wide_model(),
        {'Part': PART, 'AIEConfig': {'Iterations': 1, 'Optimize': 'resource'}},
        output_dir=tmp_path,
        project_name='rerun',
    )
    ctx = model.run_pipeline().context
    assert ctx.ir.optimizer['tiles'] == 3
    ctx.aie_config.update({'Optimize': 'throughput', 'MaxTiles': 8})
    model.run_pipeline()
    assert 3 < ctx.ir.optimizer['tiles'] == _placed_tiles(ctx) <= 8
    assert all(node.directives == {} for node in ctx.ir.logical if not node.is_folded_view)


def test_user_parallelism_constrains_the_choice_and_a_short_budget_names_the_refusals(tmp_path):
    """A partial directive fixes what it names and leaves the rest to the search."""
    directives = {'c1': {'parallelism': {'cas_num': 2}}}
    ctx = lower(_wide_model(), tmp_path, directives, part=PART, aie_config={'Optimize': 'resource'})
    chosen = {node.name: node.schedule for node in ctx.ir.logical}
    assert chosen['c1_aie']['parallelism']['cas_num'] == _splits(ctx)['c1_aie'].cas_num == 2
    with pytest.raises(ConfigRefused, match=r'(?s)MaxTiles=3.*c2_aie: .*option\(s\) refused'):
        lower(_wide_model(), tmp_path / 'short', part=AIE1_PART, aie_config={'Optimize': 'resource', 'MaxTiles': 3})


def test_a_design_placement_refuses_gives_way_to_the_next(tmp_path, monkeypatch):
    place = placement.PlaceKernels.transform
    calls = []

    def refuse_first(self, model_or_ctx):
        calls.append(1)
        if len(calls) == 1:
            raise placement.PlacementInfeasibleError('no placement for this one')
        return place(self, model_or_ctx)

    monkeypatch.setattr(placement.PlaceKernels, 'transform', refuse_first)
    ctx = lower(_wide_model(), tmp_path, part=PART, aie_config={'Optimize': 'throughput', 'MaxTiles': 8})
    # two designs tried; the pipeline then places the design found once more, at the places its trial found
    assert ctx.ir.optimizer['designs_tried'] == 2 == len(calls) - 1


def test_a_design_placement_finds_nothing_for_in_its_time_is_cut_unproven(tmp_path, monkeypatch):
    """Placement runs out of time on every design of more than three tiles: each is cut with the designs placement
    sees alike, and the search finds one within its builds, not proven the best."""
    place = placement.PlaceKernels.transform

    def time_out_when_full(self, ctx):
        rects = [placement.instance_rect(inst, 0) for inst in ctx.ir.execution]
        if sum(rect.w * rect.h for rect in rects) > 3:
            raise placement.PlacementInfeasibleError('no placement in its time', proven=False)
        return place(self, ctx)

    monkeypatch.setattr(placement.PlaceKernels, 'transform', time_out_when_full)
    config = {'Optimize': 'throughput', 'MaxTiles': 8, 'SearchBuilds': 16}
    ctx = lower(_wide_model(), tmp_path, part=PART, aie_config=config)
    assert ctx.ir.optimizer['tiles'] <= 3 and not ctx.ir.optimizer['proven']
    assert 'a design found no placement within AIEConfig PlacerTime' in ctx.ir.optimizer['doubts']


def test_a_design_whose_ops_do_not_pack_takes_a_refusal_not_a_build(tmp_path, monkeypatch):
    """Every design of more than three tiles fails the placer's packing check: each is cut with the designs placement
    sees alike as a check's refusal, so the one build SearchBuilds allows places a design."""
    place = placement.PlaceKernels.transform

    def unpacked_when_full(self, ctx):
        rects = [placement.instance_rect(inst, 0) for inst in ctx.ir.execution]
        if sum(rect.w * rect.h for rect in rects) > 3:
            raise placement.PlacementUnpacked('no placement exists: its ops do not pack')
        return place(self, ctx)

    monkeypatch.setattr(placement.PlaceKernels, 'transform', unpacked_when_full)
    config = {'Optimize': 'throughput', 'MaxTiles': 8, 'SearchBuilds': 1}
    ctx = lower(_wide_model(), tmp_path, part=PART, aie_config=config)
    assert ctx.ir.optimizer['tiles'] <= 3
    assert not any('PlacerTime' in doubt for doubt in ctx.ir.optimizer['doubts'])


_REFUSED = object()  # the outcome of a build a check refuses


class _Listed:
    """A search (`choose_parallelism._Search`) over `designs`, ranks best first, whose builds take the next of the
    shared `outcomes`: the rank placed, None for no placement, or _REFUSED."""

    builds = 10
    refusal_limit = 10

    def __init__(self, shared, designs):
        self.shared, self.alternatives, self.designs, self.solves = shared, {}, list(designs), 0

    def bound(self):
        self.solves += 1
        return next(((design, {}) for design in self.designs), None)

    def fresh(self, found):
        return found is None or found[0] in self.designs

    def rank(self, design):
        return design

    def build(self, design, picks, best):
        self.designs.remove(design)
        placed = self.shared.outcomes.pop(0)
        if placed is _REFUSED:
            self.shared.refused += 1
            return None
        self.shared.built += 1
        return None if placed is None else (placed, 'built')

    def _failure(self, what, budget=None):
        return what


def test_a_search_solves_again_only_where_its_floor_ranks_it_nearest():
    """A search's last solve bounds its designs left: the search behind is solved once, and the builds stop where no
    floor ranks better than the best built."""
    shared = SimpleNamespace(built=0, refused=0, doubts=[], outcomes=[None, (2,)])
    near = _Listed(shared, [(1,), (2,), (3,)])
    behind = _Listed(shared, [(4,)])
    search, design, _ = choose_parallelism._best_buildable([near, behind])
    assert (search, design) == (near, (2,)) and (near.solves, behind.solves) == (2, 1)


def test_designs_refused_once_built_take_no_build_but_stop_at_the_refusal_limit():
    """A design a check refuses once built takes none of SearchBuilds but one of SearchRefusals: a search refused
    every time stops at the limit, a design possibly left, instead of building every design it has."""
    shared = SimpleNamespace(built=0, refused=0, doubts=[], outcomes=[_REFUSED] * 3)
    search = _Listed(shared, [(1,), (2,), (3,)])
    search.refusal_limit = 2
    limit = r'2 designs refused once built \(AIEConfig SearchRefusals'
    with pytest.raises(choose_parallelism.SearchLimit, match=limit):
        choose_parallelism._best_buildable([search])
    assert (shared.built, shared.refused, search.designs) == (0, 2, [(3,)])


def _design(latency, interval, tiles=10):
    return choose_parallelism._Design(memtile=0, tiles=tiles, reserved=0, interval=interval, latency=latency, copies=0)


class _Ranked:
    """A 'latency' search (`choose_parallelism._Search`) over `designs`, ranked as the search ranks them, and under a
    trade only those it may take, whose builds place a design as `placed_as` has it, else as its bound."""

    builds = refusal_limit = 10
    mode = 'latency'
    rank = choose_parallelism._Search.rank

    def __init__(self, shared, designs, placed_as=None):
        self.shared, self.designs, self.placed_as, self.trade = shared, list(designs), placed_as or {}, None

    def bound(self):
        left = [design for design in self.designs if self.trade is None or self.rank(design) < UNTAKEN]
        return min(((design, {}) for design in left), key=lambda found: self.rank(found[0]), default=None)

    def fresh(self, found):
        return found is None or found[0] in self.designs

    def build(self, design, picks, best):
        self.designs.remove(design)
        self.shared.built += 1
        placed = self.placed_as.get(design, design)
        self.shared.placed.append((self, placed, 'built'))
        return placed, 'built'


def _fastest_and_traded(search):
    """The fastest design of `search` (`_best_buildable`), then what the trade over it takes (`_traded`)."""
    fastest = choose_parallelism._best_buildable([search])
    return fastest[1], choose_parallelism._traded([search], fastest)[1]


def test_a_trade_spends_a_little_latency_for_at_least_twice_the_share_of_interval():
    trade = Trade.of('latency', {'latency': 1000, 'interval': 1000})

    def rank(latency, interval, tiles=10):
        return trade.rank({'latency': latency, 'interval': interval, 'memtile': 0, 'copies': 0, 'tiles': tiles})

    assert rank(1020, 900) < UNTAKEN  # +2% latency for -10% interval
    assert rank(1050, 900) < UNTAKEN  # at TRADE_SPAN and twice the share, exactly
    assert rank(1000, 1000) == rank(1010, 960) == rank(1040, 930) == rank(1060, 800) == UNTAKEN
    assert rank(1020, 850) < rank(1020, 900) < rank(1020, 900, tiles=20)  # the most saved, then the fewest tiles
    mirrored = Trade.of('throughput', {'latency': 1000, 'interval': 1000})
    assert mirrored.rank({'latency': 900, 'interval': 1020, 'memtile': 0, 'copies': 0, 'tiles': 10}) < UNTAKEN


def test_a_trade_builds_the_design_the_fastest_outranked():
    """A design a latency step slower than the fastest, but saving 15% of its interval, is not built while the fastest
    ranks better; the trade then builds it, within the builds left."""
    fastest, slower = _design(1045, 1000), _design(1080, 850)
    shared = SimpleNamespace(built=0, refused=0, doubts=[], placed=[], outranked=[])
    assert _fastest_and_traded(_Ranked(shared, [fastest, slower])) == (fastest, slower) and shared.built == 2


def test_a_trade_takes_a_design_placed_while_finding_the_fastest_without_a_build():
    """A design whose bound ranked first placed slower than the fastest: the trade takes it as placed, building none."""
    first, fastest = _design(1000, 800), _design(1045, 1000)
    shared = SimpleNamespace(built=0, refused=0, doubts=[], placed=[], outranked=[])
    search = _Ranked(shared, [first, fastest], placed_as={first: _design(1080, 850)})
    assert _fastest_and_traded(search) == (fastest, _design(1080, 850)) and shared.built == 2


def test_a_trade_saving_too_little_keeps_the_fastest_and_the_switch_is_a_bool(tmp_path):
    fastest, slower = _design(1045, 1000), _design(1080, 960)
    shared = SimpleNamespace(built=0, refused=0, doubts=[], placed=[], outranked=[])
    assert _fastest_and_traded(_Ranked(shared, [fastest, slower])) == (fastest, fastest)
    with pytest.raises(ValueError, match='Tradeoff'):
        lower(_dense_model(), tmp_path, part=PART, aie_config={'Optimize': 'latency', 'Tradeoff': 'yes'})


def test_a_search_that_builds_nothing_says_whether_it_hit_a_limit(tmp_path, monkeypatch):
    def refuse(self, model_or_ctx):
        raise placement.PlacementInfeasibleError('no placement')

    monkeypatch.setattr(placement.PlaceKernels, 'transform', refuse)
    pinned = {'dense': {'parallelism': {'cas_num': 1, 'cas_length': 1, 'contract': 'inner'}}}
    with pytest.raises(ConfigRefused, match=r'none of the 1 designs within the tile budget can be built'):
        lower(_dense_model(), tmp_path / 'one', pinned, part=PART)
    with pytest.raises(RuntimeError, match=r'(?s)search limit.*SearchBuilds.*A design may still exist'):
        lower(_dense_model(), tmp_path / 'many', part=PART, aie_config={'SearchBuilds': 1})


@pytest.mark.parametrize('effort', list(EFFORT))
def test_effort_sets_every_budget_a_config_does_not_name(effort):
    ctx = SimpleNamespace(aie_config={'Effort': effort, 'SearchBuilds': 3}, device=None)
    assert configured(ctx, 'SearchBuilds') == 3
    assert [configured(ctx, name) for name in ('SearchTime', 'SearchRefusals', 'PlacerTime')] == [
        EFFORT[effort][name] for name in ('SearchTime', 'SearchRefusals', 'PlacerTime')
    ]


@pytest.mark.parametrize(
    'config, error',
    [
        ({'Effort': 'max'}, r"Effort='max'; expected one of \['quick', 'default', 'thorough'\]"),
        ({'PlacerTime': 0}, 'PlacerTime=0 must be a positive number'),
        ({'SearchBuild': 8}, r"no option 'SearchBuild'"),
        ({'PlacerSeconds': 400}, 'replaced by PlacerTime'),
        ({'ComputeDtype': 'float'}, 'ComputeDtype is not read'),
    ],
)
def test_an_option_out_of_range_or_unknown_is_an_error(tmp_path, config, error):
    with pytest.raises(ValueError, match=error):
        lower(_dense_model(), tmp_path, part=PART, aie_config=config)


def test_the_search_reports_each_design_as_it_goes(tmp_path, capsys):
    lower(_dense_model(), tmp_path, part=PART, aie_config={'Effort': 'quick'})
    out = capsys.readouterr().out
    assert "at AIEConfig Effort 'quick'" in out
    assert ' s  best design left: ' in out
    assert ' s  design built (1 of 2): ' in out


def test_an_error_that_is_not_a_refusal_stops_the_search(tmp_path, monkeypatch):
    def broken(self, node, config):
        raise KeyError('a bug, not a configuration the kernel refuses')

    monkeypatch.setattr(Conv2dOpImplVariant, 'work', broken)
    with pytest.raises(KeyError, match='a bug'):
        lower(_wide_model(), tmp_path, part=PART, aie_config={'Optimize': 'throughput'})


def test_dense_offers_splits_its_tiling_pads(tmp_path):
    """40 output features split three ways pad each chain to 16: a candidate a divisor rule would miss."""
    model = from_onnx(
        _dense_model(out_features=40),
        {'Part': PART, 'AIEConfig': {'Iterations': 1}},
        output_dir=tmp_path,
        project_name='dense',
    )
    ctx = model.context
    (node,) = [n for n in ctx.ir.logical if n.op_type == 'dense']
    split = {'contract': 'inner', 'cas_num': 3, 'cas_length': 1}
    assert split in get_family_resolver_registry().get('dense').parallelism_candidates(node, ctx.device)
    inst = resolve_instance(node, ctx.device, {}, {'parallelism': split})
    assert inst.config.io_views[node.outputs[0].name].tile[-1] * 3 > 40


def _concat_search(tmp_path):
    """The search of two layers' outputs concatenated into a third, and its alternatives."""
    from aie4ml.pipeline import DEFAULT_PIPELINE

    model = from_onnx(
        _concat_model(8, 8),
        {'Part': AIE1_PART, 'AIEConfig': {'Iterations': 1, 'Optimize': 'latency'}},
        output_dir=tmp_path,
        project_name='concat',
    )
    ctx = model.context
    run_aie_passes(
        ctx, [cls() for cls in DEFAULT_PIPELINE[: DEFAULT_PIPELINE.index(choose_parallelism.ChooseParallelism)]]
    )
    shared = choose_parallelism._Shared(logical_values(ctx.ir.logical), '', 0.0)
    search = choose_parallelism._Search(ctx, 'latency', 16, shared)
    return search, search._alternatives()


def test_the_program_finds_the_design_every_combination_ranks_best(tmp_path):
    """Two layers' outputs concatenated into a third: the constraint program's design ranks as the best of every
    combination of an alternative per layer and an arrival per tensor it reads, of a layout its producer's
    alternative publishes, within the tile budget and the room."""
    search, alternatives = _concat_search(tmp_path)
    assert any(len(alt.arrivals) == 2 for alt in alternatives['tail_aie'])

    def designs():
        names = list(alternatives)
        for chosen in itertools.product(*(range(len(alternatives[name])) for name in names)):
            alts = {name: alternatives[name][i] for name, i in zip(names, chosen)}
            published = {tensor: sig for alt in alts.values() for tensor, sig in alt.published}
            ways = [
                [(name, tensor, c) for c, arrival in enumerate(found) if published[tensor] in arrival.layouts]
                for name, alt in alts.items()
                for tensor, found in alt.arrivals
            ]
            for taken in itertools.product(*ways):
                arrivals = {name: {} for name in names}
                for name, tensor, c in taken:
                    arrivals[name][tensor] = c
                design = search._design(alternatives, {name: (i, arrivals[name]) for name, i in zip(names, chosen)})
                if design.tiles <= search.max_tiles and design.tiles + design.reserved <= search.room:
                    yield design

    best = min(search.rank(design) for design in designs())
    assert search.rank(search._design(alternatives, search._solve(alternatives, []))) == best


def test_a_design_built_cuts_every_design_placed_alike_that_costs_no_less(tmp_path):
    """Once a design is built, the search builds none placed alike that costs no less in every layer: whatever
    placement makes of it, it ranks no better. An alternative of one kernel slower is cut with the one built; one of
    a kernel faster is still to build."""
    search, alternatives = _concat_search(tmp_path)
    picks = search._solve(alternatives, [])
    built = choose_parallelism._keys(alternatives, picks, choose_parallelism._alike)
    i = picks['tail_aie'][0]
    alt = alternatives['tail_aie'][i]
    for change in (1, -1):
        alternatives['tail_aie'].append(replace(alt, cycles=tuple(cc + change for cc in alt.cycles)))
    cut = choose_parallelism._groups(alternatives, built, choose_parallelism._alike, choose_parallelism._no_better)
    (cut_alts,) = (indices for name, tensor, indices in cut if name == 'tail_aie' and tensor is None)
    slower, faster = len(alternatives['tail_aie']) - 2, len(alternatives['tail_aie']) - 1
    assert {i, slower} <= cut_alts and faster not in cut_alts
    with_slower = choose_parallelism._keys(
        alternatives, {**picks, 'tail_aie': (slower, picks['tail_aie'][1])}, choose_parallelism._alike
    )
    assert choose_parallelism._ranks_no_better(with_slower, built)
    assert not choose_parallelism._ranks_no_better(built, with_slower)


def test_latency_mode_ranks_latency_before_interval():
    """Of a design that finishes the first inference sooner and one that takes the next one sooner, 'latency' ranks
    the first best and 'throughput' the second."""
    soon = choose_parallelism._Design(0, 8, 0, 2000, 5000, 0)
    steady = choose_parallelism._Design(0, 8, 0, 1000, 9000, 0)
    search = object.__new__(choose_parallelism._Search)
    search.trade = None
    for mode, best in (('latency', soon), ('throughput', steady)):
        search.mode = mode
        assert min((soon, steady), key=search.rank) is best


def test_of_designs_alike_the_one_sharing_the_most_buffers_ranks_best():
    shared = choose_parallelism._Design(0, 8, 0, 1000, 5000, 0)
    copied = choose_parallelism._Design(0, 8, 0, 1000, 5000, 2)  # two hand-overs a DMA copies
    search = object.__new__(choose_parallelism._Search)
    search.trade = None
    for mode in MODES:
        search.mode = mode
        assert search.rank(shared) < search.rank(copied)


def test_an_unknown_mode_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Optimize='fast'"):
        lower(_wide_model(), tmp_path, part=PART, aie_config={'Optimize': 'fast'})


def test_performance_is_the_former_name_of_throughput(tmp_path):
    ctx = lower(_wide_model(), tmp_path, part=PART, aie_config={'Optimize': 'performance', 'MaxTiles': 8})
    assert ctx.ir.optimizer['mode'] == 'throughput'


def _encoder_model(tokens=16, features=64, ffn=128):
    """One pre-LN transformer block: LayerNorm, Q/K/V, Q.K^T, Softmax, .V, projection and residual Add, then
    LayerNorm, a ReLU MLP and residual Add. Q, K and V alive at once multiply the search's states."""
    rng = np.random.default_rng(0)
    nodes: list = []
    inits: list = [*qparams('x')]
    dq(nodes, 'x_q', 'x', 'x')

    def dense(src, name, k, n, relu=False):
        dq(nodes, f'{name}_wq', f'{name}_w', f'{name}_w')
        nodes.append(helper.make_node('MatMul', [src, f'{name}_w'], [f'{name}_mm'], name=name))
        out = f'{name}_mm'
        if relu:
            nodes.append(helper.make_node('Relu', [out], [f'{name}_relu']))
            out = f'{name}_relu'
        qdq(nodes, out, f'{name}_out', f'{name}_o')
        inits.extend([*qparams(f'{name}_w', frac=6), *qparams(f'{name}_o', unsigned=relu)])
        inits.append(numpy_helper.from_array(rng.integers(-3, 4, (k, n), dtype=np.int8), f'{name}_wq'))
        return f'{name}_out'

    def layernorm(src, name):
        inits.extend(
            [
                numpy_helper.from_array(np.ones(features, np.float32), f'{name}_g'),
                numpy_helper.from_array(np.zeros(features, np.float32), f'{name}_b'),
            ]
        )
        nodes.append(
            helper.make_node(
                'LayerNormalization', [src, f'{name}_g', f'{name}_b'], [f'{name}_ln'], name=name, epsilon=2.0**-8
            )
        )
        qdq(nodes, f'{name}_ln', f'{name}_out', f'{name}_o')
        inits.extend(qparams(f'{name}_o', frac=5))
        return f'{name}_out'

    def add(a, b, name):
        nodes.append(helper.make_node('Add', [a, b], [f'{name}_sum'], name=name))
        qdq(nodes, f'{name}_sum', f'{name}_out', f'{name}_o')
        inits.extend(qparams(f'{name}_o'))
        return f'{name}_out'

    h = layernorm('x', 'ln1')
    q, k, v = (dense(h, name, features, features) for name in 'qkv')
    nodes.append(helper.make_node('Transpose', [k], ['k_t'], perm=[1, 0], name='k_t'))
    nodes.append(helper.make_node('MatMul', [q, 'k_t'], ['scores_mm'], name='scores'))
    qdq(nodes, 'scores_mm', 's', 's')
    nodes.append(helper.make_node('Softmax', ['s'], ['sm'], name='softmax', axis=-1))
    qdq(nodes, 'sm', 'p', 'p')
    nodes.append(helper.make_node('MatMul', ['p', v], ['ctx_mm'], name='ctx'))
    qdq(nodes, 'ctx_mm', 'c', 'c')
    x = add('x', dense('c', 'proj', features, features), 'res1')
    y = add(x, dense(dense(layernorm(x, 'ln2'), 'fc1', features, ffn, relu=True), 'fc2', ffn, features), 'res2')
    inits.extend([*qparams('s', frac=3), *qparams('p', frac=8, unsigned=True), *qparams('c')])
    return make_model(
        'encoder',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [tokens, features])],
        outputs=[(y, TensorProto.FLOAT, [tokens, features])],
        initializers=inits,
    )


def test_row_chains_gather_through_ordered_merges(tmp_path):
    """K and V in two row chains feed single-chain Q.K^T and .V: each a gather, which an ordered packet merge makes
    direct where the part has one, as nothing else reads K or V -- and nothing else does (AIE1 has none). LayerNorm's
    two chains feed a single-chain Q too, but also K and V: a merge's producer streams carry packet headers ADF would
    hand those plain readers, so that gather takes a memory tile."""
    split = {'parallelism': {'cas_num': 2, 'cas_length': 1, 'contract': 'outer'}}
    whole = {'parallelism': {'cas_num': 1, 'cas_length': 1, 'contract': 'outer'}}
    one = {'parallelism': {'cas_num': 1, 'cas_length': 1, 'contract': 'inner'}}
    directives = {
        'ln1': split, 'k': split, 'v': split, 'q': one, 'scores': whole, 'softmax': whole, 'ctx': whole,
        'proj': one, 'ln2': one, 'fc1': one, 'fc2': one,
    }  # fmt: skip
    ctx = lower(_encoder_model(), tmp_path, directives)
    plan = ctx.ir.physical.plan
    # and the residual around the MLP, its skip held by a memory tile (below)
    assert [buffer['tensor'] for buffer in plan['buffers']] == ['ln1_ln', 'res1_sum']
    assert sorted((m['tensor'], len(m['writers']), len(m['readers'])) for m in plan['merges']) == [
        ('k_mm', 2, 1),
        ('v_mm', 2, 1),
    ]
    (leg,) = [
        leg
        for entry in TransportCollector(ctx.ir.execution).collect()
        for leg in entry.consumers
        if entry.producer.node is not None
        and (entry.producer.node.name, leg.consumer.node.name) == ('k_aie', 'scores_aie')
    ]
    assert direct_pairing(ctx.ir.execution, leg.logical_tensor, leg.producer, leg.consumer, merge=True) == (
        None,
        ((0, 0), (1, 0)),
    )
    assert direct_pairing(ctx.ir.execution, leg.logical_tensor, leg.producer, leg.consumer, merge=False)[0]


def _residual_model(depth: int, tokens=16, features=64):
    """d0 = Dense(x), then d0 + `depth` Dense after d0: a sum the last of them fuses, reading d0 as its residual."""
    nodes, inits = [], [*qparams('x'), *qparams('res_o')]
    dq(nodes, 'x_q', 'x', 'x')
    skip = branch = _sized_dense(nodes, inits, 'x', 'd0', features, features, 0, 5)
    for i in range(1, depth + 1):
        branch = _sized_dense(nodes, inits, branch, f'd{i}', features, features, i, 5)
    nodes.append(helper.make_node('Add', [skip, branch], ['res_sum'], name='res'))
    qdq(nodes, 'res_sum', 'y', 'res_o')
    return make_model(
        'residual',
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [tokens, features])],
        outputs=[('y', TensorProto.FLOAT, [tokens, features])],
        initializers=inits,
    )


@pytest.mark.parametrize('depth', [2, 3])
def test_a_skip_around_two_kernels_takes_a_memory_tile(tmp_path, depth):
    """A direct leg holds two frames, so d0 would wait on its longer path into the sum every other frame: around two
    kernels (d1, d2) the skip takes a memory tile, which holds two more; around one (d1) it stays direct."""
    ctx = lower(_residual_model(depth), tmp_path)
    readers = [r['target'] for b in ctx.ir.physical.plan['buffers'] if b['tensor'] == 'd0_mm' for r in b['readers']]
    assert any(target.startswith(f'd{depth}_aie') for target in readers) == (depth == 3)


def test_a_direct_route_one_end_asks_for_is_honoured(tmp_path):
    """io_route names a mode at one end; the other end's default leaves it in force. LayerNorm's gather into the
    single-chain Q takes a memory tile (above): asked to be direct, it is refused rather than staged."""
    split = {'parallelism': {'cas_num': 2, 'cas_length': 1, 'contract': 'outer'}}
    whole = {'parallelism': {'cas_num': 1, 'cas_length': 1, 'contract': 'outer'}}
    one = {'parallelism': {'cas_num': 1, 'cas_length': 1, 'contract': 'inner'}}
    directives = {
        'ln1': split, 'k': split, 'v': split, 'q': {**one, 'io_route': {'inputs': {'ln1_ln': 'direct'}}},
        'scores': whole, 'softmax': whole, 'ctx': whole, 'proj': one, 'ln2': one, 'fc1': one, 'fc2': one,
    }  # fmt: skip
    with pytest.raises(ConfigRefused, match='io_route=direct requested'):
        lower(_encoder_model(), tmp_path, directives)


def test_a_transformer_block_is_searched_in_both_modes(tmp_path):
    """Q, K and V alive at once once overflowed the search, and a LayerNorm left to split itself cut its rows below
    a microtile band; both modes now find a design, and 'throughput' splits the row-wise layers by rows."""
    ctx = lower(_encoder_model(), tmp_path / 'resource', aie_config={'Optimize': 'resource'})
    assert ctx.ir.optimizer['tiles'] == _placed_tiles(ctx)
    budget = 2 * ctx.ir.optimizer['tiles']
    ctx = lower(_encoder_model(), tmp_path / 'throughput', aie_config={'Optimize': 'throughput', 'MaxTiles': budget})
    assert ctx.ir.optimizer['tiles'] == _placed_tiles(ctx) <= budget
    assert _splits(ctx)['softmax_aie'].cas_num > 1


@pytest.mark.requires_vitis
@pytest.mark.parametrize('part', PARTS.values(), ids=PARTS.keys())
def test_an_optimized_design_runs_on_the_aie(tmp_path, part):
    """The chosen multi-tile design through the AIE compiler and aiesim, bit-exact against ONNX Runtime."""
    feeds = np.random.default_rng(21).integers(-40, 40, size=(2, 1, H, W, 8), dtype=np.int8)
    assert_aie_matches_onnx(
        _wide_model(),
        {'x_q': feeds},
        {},
        tmp_path,
        max_code_diff=0,
        part=part,
        iterations=2,
        per_iteration=True,
        aie_config={'Optimize': 'throughput', 'MaxTiles': 8},
    )
