from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from aie4ml.cost.calibrate import ROLES, Plan
from aie4ml.cost.listing import CHECKED
from aie4ml.cost.probe import compiled_kernels
from aie4ml.cost.variants import DESCRIPTORS
from aie4ml.errors import BuildFailed
from aie4ml.op_impls.registry import get_op_impl_registry


def test_calibration_picks_legal_points_inside_the_region_and_holds_validation_points_out(tmp_path):
    space = dataclasses.replace(
        DESCRIPTORS['dense'].space,
        choices={
            'act_bits': (8,),
            'weight_bits': (8, 16),
            'out_bits': (8,),
            'bias': (True,),
            'relu': (True,),
            'pool': (0,),
        },
        shape={'rows': (4, 8), 'k': (16, 48, 96, 192), 'n': (16, 32, 64)},
        lengths=(1,),
    )
    variant = next(v for v in get_op_impl_registry().candidates('dense') if v.variant_id == 'dense.b.r.v1')
    region = {'tile_inner_lhs': 48, 'tile_inner_rhs': 32}
    plan = Plan(space, variant, 'xcvc1902-vsva2197-2mp-e-s', 'C', {**region, 'pool.rows': 16}, tmp_path, jobs=2)
    plan.survey({})
    assert plan.region == region  # a pooled Dense's feature: no kernel of this variant holds it
    (group,) = plan.choices  # int8 x int16 weights: refused by lowering
    plan.extend(group, 1, fit=6, validate=2, least=True)
    picked = plan.picked[(group, 1)]
    assert [d['features'] for d in picked['least']] == [{'full_outer': 4, 'tile_inner_lhs': 16, 'tile_inner_rhs': 16}]
    fit, validate = ([tuple(d['features'].values()) for d in picked[kind]] for kind in ('fit', 'validate'))
    assert len(fit) == 6 and len(validate) == 2 and not set(fit) & set(validate)
    assert all(k >= 48 and n >= 32 for _, k, n in fit + validate)
    assert {(4, 48, 32), (8, 192, 32)} <= set(fit)  # the region's corners come first


def test_a_design_that_failed_to_build_is_picked_no_more(tmp_path):
    """Its class's next sample is the farthest point left: the failed one, picked again, would take every later
    round's sample of its class."""
    space = dataclasses.replace(DESCRIPTORS['add'].space, shape={'rows': (8, 16, 32, 64), 'cols': (8,)})
    variant = next(v for v in get_op_impl_registry().candidates('add') if v.variant_id == 'add.v1')
    plan = Plan(space, variant, 'xc2ve3858-ssva2112-2mp-e-s', 'C', {}, tmp_path, jobs=1)
    rows = (8, 16, 32, 64)
    plan.surveyed[('g', 1)] = [{'name': f'r{r}', 'point': {'rows': r, 'cols': 8}, 'features': {}} for r in rows]
    plan.extend('g', 1, fit=1, validate=0, least=True)
    assert [d['name'] for d in plan.designs()] == ['r64', 'r8']  # fit, then the least
    plan.drop({'r64'})
    plan.extend('g', 1, fit=1, validate=0, least=False)
    assert [d['name'] for d in plan.designs()] == ['r32', 'r8']


def test_calibration_finds_every_group_a_shape_selects(tmp_path):
    """One choice reaches several code groups: a Dense kernel takes four row blocks a step where its rows align to
    them (64 on AIE-MLv2), two where they do not (16)."""
    space = dataclasses.replace(
        DESCRIPTORS['dense'].space,
        choices={
            'act_bits': (8,),
            'weight_bits': (8,),
            'out_bits': (8,),
            'bias': (True,),
            'relu': (False,),
            'pool': (0,),
        },
        shape={'rows': (16, 64), 'k': (64,), 'n': (16,)},
        lengths=(1,),
    )
    variant = next(v for v in get_op_impl_registry().candidates('dense') if v.variant_id == 'dense.b.r.v1')
    plan = Plan(space, variant, 'xc2ve3858-ssva2112-2mp-e-s', 'C', {}, tmp_path, jobs=2)
    plan.survey({})
    assert {json.loads(group)['row_blocks'] for group in plan.choices} == {2, 4}


def _broken_build(job, out):
    raise BuildFailed('Make target "compile" failed')


def _compiled(evidence, design, refused=False):
    """The design's kernels as a compile before gave them (`refused`: as Vitis refused them), from today's sources."""
    from aie4ml.cost import calibrate

    for kernel in design['kernels']:
        fingerprints = calibrate.source_fingerprints(kernel['kernel'], kernel['template'])
        source, fingerprint = next(iter(fingerprints.items()))
        compiled = {'source': source, 'fingerprint': fingerprint, 'plan': None, 'static': 3, 'wrapper': 0}
        refusal = {**calibrate._REFUSED, 'refusal': 'failed', 'fingerprints': fingerprints}
        evidence.kernels[kernel['key']] = refusal if refused else {**compiled, 'cycles': None}


def test_a_design_vitis_fails_to_build_is_refused_once_and_calibration_goes_on(tmp_path, monkeypatch):
    from aie4ml.cost import calibrate

    space = dataclasses.replace(
        DESCRIPTORS['dense'].space,
        choices={
            'act_bits': (8,),
            'weight_bits': (8,),
            'out_bits': (8,),
            'bias': (True,),
            'relu': (True,),
            'pool': (0,),
        },
        shape={'rows': (4,), 'k': (48, 96), 'n': (32,)},
        lengths=(1,),
    )
    variant = next(v for v in get_op_impl_registry().candidates('dense') if v.variant_id == 'dense.b.r.v1')
    plan = Plan(space, variant, 'xcvc1902-vsva2197-2mp-e-s', 'C', {}, tmp_path / 'designs', jobs=1)
    plan.survey({})
    (group,) = plan.choices
    plan.extend(group, 1, fit=2, validate=0, least=False)
    evidence = calibrate.Evidence(tmp_path / 'evidence.json')
    monkeypatch.setattr(calibrate, '_measure', _broken_build)
    failed = calibrate._build(plan, plan.designs(), evidence, 1, False, CHECKED)
    assert failed == {d['name'] for d in plan.designs()} and len(failed) == 2
    assert all('compile' in kernel['refusal'] for kernel in evidence.kernels.values())
    assert calibrate._build(plan, plan.designs(), calibrate.Evidence(evidence.path), 1, False, CHECKED) == failed
    plan.drop(failed)
    assert plan.designs() == []


# A worker's build past its limit: a tool in a session of its own, as the AIE compiler starts one, forking another,
# its output read as `AIEModel.build` reads make's.
SLOW_BUILD = """
import subprocess
from aie4ml.cost import calibrate
from aie4ml.errors import BuildFailed
calibrate.BUILD_LIMIT = 1
try:
    with calibrate._limited('slow'):
        script = 'echo $$ > {pids}; sleep 60 & echo $! >> {pids}; wait'
        if subprocess.run(['setsid', 'sh', '-c', script], capture_output=True).returncode:
            raise BuildFailed('make failed')
except BuildFailed as error:
    print(error)
"""


def test_a_build_past_its_limit_is_stopped_whole_and_fails(tmp_path):
    from aie4ml.cost import calibrate

    pids = tmp_path / 'pids'
    env = {**os.environ, 'PYTHONPATH': str(Path(calibrate.__file__).parents[2])}
    run = subprocess.run(
        [sys.executable, '-c', SLOW_BUILD.format(pids=pids)], capture_output=True, text=True, env=env, timeout=30
    )
    assert run.stdout.strip() == 'slow: stopped after building 1 s', run.stderr[-2000:]
    assert not any(_alive(int(pid)) for pid in pids.read_text().split())


def _alive(pid: int) -> bool:
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def test_a_design_failing_to_simulate_leaves_its_kernels_compiled_records(tmp_path, monkeypatch):
    """Its kernels compiled before, a stall design whose build fails is dropped, but they keep their records: the
    design failed, not they, and a later run may simulate them in another."""
    from aie4ml.cost import calibrate

    space = dataclasses.replace(
        DESCRIPTORS['dense'].space,
        choices={
            'act_bits': (8,),
            'weight_bits': (8,),
            'out_bits': (8,),
            'bias': (True,),
            'relu': (True,),
            'pool': (0,),
        },
        shape={'rows': (4,), 'k': (48,), 'n': (32,)},
        lengths=(1,),
    )
    variant = next(v for v in get_op_impl_registry().candidates('dense') if v.variant_id == 'dense.b.r.v1')
    plan = Plan(space, variant, 'xcvc1902-vsva2197-2mp-e-s', 'C', {}, tmp_path / 'designs', jobs=1)
    plan.survey({})
    (group,) = plan.choices
    plan.extend(group, 1, fit=1, validate=0, least=False)
    (design,) = plan.designs()
    evidence = calibrate.Evidence(tmp_path / 'evidence.json')
    _compiled(evidence, design)
    monkeypatch.setattr(calibrate, '_measure', _broken_build)
    assert calibrate._build(plan, [design], evidence, 1, True, CHECKED) == {design['name']}
    assert all(evidence.measured(kernel)['static'] == 3 for kernel in design['kernels'])


def test_only_a_simulated_designs_project_outlives_its_build(tmp_path, monkeypatch):
    """A compiled design's project goes once its kernels are read, a failed build's with its error: only a simulated
    one, read again, stays."""
    from aie4ml.cost import calibrate

    def build(job, out):
        (out / job[0]).mkdir()
        if job[0] == 'broken':
            raise BuildFailed('Make target "all" failed')
        return {}

    monkeypatch.setattr(calibrate, '_kernels', build)
    for name, simulate in (('compiled', False), ('simulated', True)):
        assert calibrate._measure((name, None, None, None, simulate, 1, 'part', CHECKED), tmp_path) == {}
    with pytest.raises(BuildFailed):
        calibrate._measure(('broken', None, None, None, True, 1, 'part', CHECKED), tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ['simulated']


def test_a_variant_stopped_mid_calibration_keeps_its_last_rounds_fit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from aie4ml.cost import calibrate

    space = dataclasses.replace(
        DESCRIPTORS['dense'].space,
        choices={
            'act_bits': (8,),
            'weight_bits': (8,),
            'out_bits': (8,),
            'bias': (True,),
            'relu': (True,),
            'pool': (0,),
        },
        shape={'rows': (4,), 'k': (48, 96), 'n': (32,)},
        lengths=(1,),
    )
    variant = next(v for v in get_op_impl_registry().candidates('dense') if v.variant_id == 'dense.b.r.v1')
    plan = Plan(space, variant, 'xcvc1902-vsva2197-2mp-e-s', 'C', {}, tmp_path / 'designs', jobs=1)
    plan.survey({})
    (group,) = plan.choices
    builds = iter([set(), set()])  # round 1's; round 2 is stopped

    def build(*_):
        return next(builds)

    monkeypatch.setattr(calibrate, '_build', build)
    monkeypatch.setattr(
        calibrate, '_gate', lambda *_: ({(group, 1): {None}}, {}, {'missed'}, SimpleNamespace(models={}))
    )
    evidence = calibrate.Evidence(tmp_path / 'evidence.json')
    with pytest.raises(StopIteration):
        calibrate._calibrate_variant(plan, evidence, 1, 0.1, 6, CHECKED, tmp_path)
    fit = json.loads((tmp_path / 'dense.b.r.v1.json').read_text())
    assert fit == {'region': {}, 'records': [], 'excluded': ['missed']}


def test_a_run_fits_on_every_design_an_earlier_run_measured(tmp_path):
    """Compiled before, a legal design inside the region joins the fit at no build, but one the earlier run held out
    is held out again; one the evidence lacks or refused, one outside the region and one picked already do not."""
    from aie4ml.cost import calibrate

    space = dataclasses.replace(
        DESCRIPTORS['dense'].space,
        choices={
            'act_bits': (8,),
            'weight_bits': (8,),
            'out_bits': (8,),
            'bias': (True,),
            'relu': (True,),
            'pool': (0,),
        },
        shape={'rows': (4,), 'k': (48, 96, 192), 'n': (16, 32, 64)},
        lengths=(1,),
    )
    variant = next(v for v in get_op_impl_registry().candidates('dense') if v.variant_id == 'dense.b.r.v1')
    plan = Plan(space, variant, 'xcvc1902-vsva2197-2mp-e-s', 'C', {'tile_inner_lhs': 96}, tmp_path, jobs=1)
    plan.survey({})
    (group,) = plan.choices
    plan.extend(group, 1, fit=0, validate=1, least=False)
    (held,) = plan.picked[group, 1]['validate']
    evidence = calibrate.Evidence(tmp_path / 'evidence.json')
    legal = sorted(plan.surveyed[group, 1], key=lambda d: d['name'])
    inside = [d for d in legal if d['features']['tile_inner_lhs'] >= 96 and d is not held]
    outside = [d for d in legal if d['features']['tile_inner_lhs'] < 96]
    assert len(inside) > 3 and outside
    adopted, refused, earlier = inside[:3]  # the rest unmeasured
    for design in (held, adopted, earlier, *outside):
        _compiled(evidence, design)
    _compiled(evidence, refused, refused=True)
    plan.adopt(evidence, held_out={earlier['name']})
    picked = {use: [d['name'] for d in designs] for use, designs in plan.picked[group, 1].items()}
    assert picked['fit'] == [adopted['name']] and picked['validate'] == [held['name'], earlier['name']]


def _rebuilt(job, out):
    """A build from changed sources: out/kernels.json's kernels, by design, compiled to the schedules it gives them;
    a simulated one marks its design and measures them anew."""
    name, simulate = job[0], job[4]
    designs = json.loads((out / 'kernels.json').read_text())
    if simulate:
        (out / f'simulated_{name}').touch()
    found = designs[name] if simulate else {key: k for kernels in designs.values() for key, k in kernels.items()}
    return {key: {**kernel, 'cycles': 12.0 if simulate else None} for key, kernel in found.items()}


def test_a_kernel_compiled_to_the_same_schedule_keeps_its_simulated_cycles(tmp_path, monkeypatch):
    """Sources changed since two kernels were simulated: compiled again, the one whose schedule held keeps its cycles;
    only the one whose schedule changed is simulated again."""
    from aie4ml.cost import calibrate

    space = dataclasses.replace(
        DESCRIPTORS['dense'].space,
        choices={
            'act_bits': (8,),
            'weight_bits': (8,),
            'out_bits': (8,),
            'bias': (True,),
            'relu': (True,),
            'pool': (0,),
        },
        shape={'rows': (4,), 'k': (48, 96), 'n': (32,)},
        lengths=(1,),
    )
    variant = next(v for v in get_op_impl_registry().candidates('dense') if v.variant_id == 'dense.b.r.v1')
    plan = Plan(space, variant, 'xcvc1902-vsva2197-2mp-e-s', 'C', {}, tmp_path / 'designs', jobs=1)
    plan.survey({})
    (group,) = plan.choices
    plan.extend(group, 1, fit=2, validate=0, least=False)
    held, changed = plan.designs()
    schedule = {'plan': {'hardware': False, 'trips': 1, 'items': [3]}, 'static': 3, 'wrapper': 0}
    evidence = calibrate.Evidence(tmp_path / 'evidence.json')
    now = {}
    for design in (held, changed):
        now[design['name']] = {}
        for kernel in design['kernels']:
            source, fingerprint = next(
                iter(calibrate.source_fingerprints(kernel['kernel'], kernel['template']).items())
            )
            evidence.kernels[kernel['key']] = {'source': source, 'fingerprint': 'before', **schedule, 'cycles': 9.0}
            compiled = schedule if design is held else {**schedule, 'static': 4}
            now[design['name']][kernel['key']] = {'source': source, 'fingerprint': fingerprint, **compiled}
    (tmp_path / 'designs').mkdir(exist_ok=True)
    (tmp_path / 'designs' / 'kernels.json').write_text(json.dumps(now))
    monkeypatch.setattr(calibrate, '_measure', _rebuilt)
    assert calibrate._build(plan, plan.designs(), evidence, 1, True, CHECKED) == set()
    assert [p.name for p in (tmp_path / 'designs').glob('simulated_*')] == [f"simulated_{changed['name']}"]
    cycles = {design['name']: {evidence.measured(k)['cycles'] for k in design['kernels']} for design in (held, changed)}
    assert cycles == {held['name']: {9.0}, changed['name']: {12.0}}


def test_the_gate_samples_the_loop_classes_a_fit_misses_and_ignores_kernels_it_cannot_count():
    """A validation kernel the fit estimates exactly passes; one it misses by more than the gate marks its loop class
    to sample and to leave out; a kernel the listing reader cannot count (static None) is no evidence either way."""
    from types import SimpleNamespace

    from aie4ml.cost import calibrate
    from aie4ml.cost.proxy import loop_class
    from cost.test_proxy import GROUP, _calibration, _record

    fit = [{**r, 'key': f'fit{i}', 'use': 'fit'} for i, r in enumerate(_calibration())]
    exact = {**_record(2, 5, 9), 'key': 'exact', 'use': 'validate'}
    off = {**_record(2, 3, 9), 'key': 'off', 'use': 'validate', 'design': 'e'}
    off['static'] *= 1.5
    uncounted = {**_record(1, 1, 4), 'static': None, 'key': 'uncounted', 'use': 'validate'}

    def designs(name, *records):
        return {'fit': [], 'least': [], 'validate': [{'name': name, 'kernels': list(records)}]}

    plan = SimpleNamespace(
        variant=SimpleNamespace(variant_id='dense.b.r.v1'),
        region={},
        surveyed={},
        failed=set(),
        picked={(GROUP, 1): designs('d', exact, uncounted), (GROUP, 3): designs('e', off)},
    )
    sample, _, missed, proxy = calibrate._gate(fit + [exact, off, uncounted], plan, 0.1)
    loop = loop_class(off['trips'], proxy.models[f'dense.b.r.v1 single {GROUP}']['thresholds'])
    assert sample == {(GROUP, 3): {('single', loop)}}
    assert missed == {f'dense.b.r.v1 single {GROUP} {loop}'}


@pytest.mark.parametrize('misses', [(False, True), (False,), (False, False)], ids=['a-miss', 'one', 'all-passed'])
def test_the_gate_probes_every_unmeasured_class_once(monkeypatch, misses):
    """Every class a design can still take inside the region, none calibrated and none with a validation kernel
    already, takes one validation kernel, whether or not those before it passed; a class a validation kernel misses
    is sampled."""
    from types import SimpleNamespace

    from aie4ml.cost import calibrate
    from cost.test_proxy import GROUP, MODEL, _record

    proxy = SimpleNamespace(models={MODEL: {'classes': {'[1, 1, 4]': 0}, 'thresholds': [99, 99, 99]}})
    monkeypatch.setattr(calibrate.KernelProxy, 'calibrate', lambda *_: proxy)
    monkeypatch.setattr(calibrate, 'static', lambda _, r: r['static'] * (1.5 if r['miss'] else 1.0))

    def design(name, J, Kt=4):
        return {'name': name, 'features': {'Kt': Kt}, 'kernels': [{**_record(1, J, Kt, design=name), 'key': name}]}

    held = [design(f'v{J}', J) for J in range(2, 2 + len(misses))]
    records = [{**d['kernels'][0], 'use': 'validate', 'miss': miss} for d, miss in zip(held, misses)]
    plan = SimpleNamespace(
        variant=SimpleNamespace(variant_id='dense.b.r.v1'),
        region={'Kt': 4},
        failed={'failed'},
        picked={(GROUP, 1): {'fit': [], 'least': [], 'validate': held}},
        surveyed={
            (GROUP, 1): held
            + [design(f's{J}', J) for J in (5, 6, 7)]
            + [design('measured', 1), design('outside', 8, Kt=2), design('failed', 9)]
        },
    )
    sample, probe, missed, _ = calibrate._gate(records, plan, 0.1)
    assert probe == {(GROUP, 1): [('single', f'[1, {J}, 4]') for J in (5, 6, 7)]}
    assert missed == ({f'{MODEL} [1, 3, 4]'} if True in misses else set())
    assert sample == ({(GROUP, 1): {('single', '[1, 3, 4]')}} if True in misses else {})


def test_a_stream_kernel_names_its_cascade_role():
    """A stream kernel's class names its role, then the ends it streams: the compiler report gives each its role."""
    roles = {
        'dense_first_stream': 'first',
        'dense_middle_stream': 'middle',
        'dense_last_stream_in': 'last',
        'dense_single_stream_out': 'single',
        'dense_last': 'last',
    }
    names = [f'_ZN{len(name)}{name}I5L1CfgE3runEv' for name in roles]
    report = {
        'blockTypes': {str(i): {'mangledName': name, 'srcFile': 'k.cpp'} for i, name in enumerate(names)},
        'blockInstances': {str(i): {'blockType': str(i), 'qualifiedGraphName': 'top.l1'} for i in range(len(names))},
        'mapping': {'blockInstanceMapping': {str(i): {'coreInfo': {'column': i, 'row': 0}} for i in range(len(names))}},
    }
    assert [kernel.role for kernel in compiled_kernels(report, ROLES)] == list(roles.values())


def test_a_survey_keeps_its_variants_kernels_not_those_feeding_it(tmp_path):
    """A whole attention reads Q, K and V from Dense ops directed apart, in the microtile chosen: the survey's kernels
    are the attention's alone."""
    space = dataclasses.replace(
        DESCRIPTORS['attention'].space,
        choices={'bias': (0,), 'logits': (8,), 'microtile_rows': (4,)},
        shape={'queries': (16,), 'tokens': (32,), 'head_dim': (16,), 'model_dim': (16,)},
        lengths=(1,),
    )
    variant = next(v for v in get_op_impl_registry().candidates('attention') if v.variant_id == 'attention.i8.v1')
    plan = Plan(space, variant, 'xc2ve3858-ssva2112-2mp-e-s', 'C', {}, tmp_path, jobs=1)
    plan.survey({})
    ((group, length),) = plan.surveyed
    (design,) = plan.surveyed[group, length]
    assert {kernel['variant'] for kernel in design['kernels']} == {'attention.i8.v1'}
    assert json.loads(group)['microtile_rows.q'] == 4


def test_a_survey_model_is_held_to_its_directed_tiles():
    """Lowering may use only the tiles a survey model's parallelism directives give it; a model of an undirected
    layer has no such bound."""
    from aie4ml.cost.calibrate import _directed_tiles

    directed = {
        'L1': {'parallelism': {'cas_num': 2, 'cas_length': 3}},
        'L2': {'parallelism': {'cas_num': 1, 'cas_length': 1}},
    }
    assert _directed_tiles(directed) == 7
    assert _directed_tiles({'L1': {'ports': {}}}) is None
    assert _directed_tiles({}) is None


def test_only_the_transport_vehicle_refits_the_transport(tmp_path, monkeypatch):
    """Another Dense flavour calibrated alone keeps the transport an earlier run of the vehicle fitted, and its artifact
    is written with it; with no such run it is refused, naming the vehicle."""
    from aie4ml.cost import calibrate, transport

    monkeypatch.setattr(calibrate, '_compiler', lambda generation: 'C')
    monkeypatch.setattr(calibrate.Plan, 'survey', lambda self, only: None)
    monkeypatch.setattr(calibrate, '_preflight', lambda *_: CHECKED)
    monkeypatch.setattr(calibrate, '_calibrate_variant', lambda *_: None)
    monkeypatch.setattr(calibrate, '_fit_transport', lambda *_: pytest.fail('the vehicle alone refits the transport'))
    saved = []
    monkeypatch.setattr(calibrate, '_save_artifact', lambda fitted, fit, calibrated: saved.append((fit, calibrated)))
    part = 'xc2ve3858-ssva2112-2MP-e-S'
    run = (['dense.b.r.row.v1'], part, {}, {}, tmp_path, 1, 1, 0.1, 1)
    with pytest.raises(RuntimeError, match=transport.VEHICLE.replace('.', r'\.')):
        calibrate.calibrate(*run)
    fit = {'link_latency': 1, 'transport': {'boundary': 50.0, 'lock': 0.0, 'dma': 40.0}}
    (tmp_path / part / 'C').mkdir(parents=True, exist_ok=True)
    (tmp_path / part / 'C' / 'transport.json').write_text(json.dumps(fit))
    calibrate.calibrate(*run)
    assert saved == [(fit, ['dense.b.r.row.v1'])]


def test_a_kept_simulation_stands_only_for_the_sources_it_was_built_from(tmp_path, monkeypatch):
    """A transport benchmark lists no kernels whose fingerprints would tell a stale project: its simulation is
    reused only while lowering writes it the sources it was built from."""
    from types import SimpleNamespace

    from aie4ml.cost import calibrate

    project = tmp_path / 'handoff'
    (project / 'src').mkdir(parents=True)
    (project / 'src' / 'graph_plan.h').write_text('as built')
    (project / calibrate._WRITTEN).write_text(calibrate._written(project))
    monkeypatch.setattr(calibrate, '_measured', lambda _: {'latency': 1.0, 'interval': 1.0})
    now = {'graph': 'as built'}

    def lowered(model, directives, part, name, out, written=False):
        (out / name / 'src').mkdir(parents=True)
        (out / name / 'src' / 'graph_plan.h').write_text(now['graph'])

    monkeypatch.setattr(calibrate, '_lowered', lowered)
    plan, design = SimpleNamespace(part='p', model=lambda _: (None, {}, {})), {'name': 'handoff'}
    assert calibrate._current(plan, design, tmp_path)
    now['graph'] = 'placed otherwise'
    assert not calibrate._current(plan, design, tmp_path)
