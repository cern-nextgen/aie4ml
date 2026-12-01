from __future__ import annotations

from types import SimpleNamespace

import pytest
from aie4ml.cost import proxy as proxy_module
from aie4ml.cost.proxy import KernelProxy, cascade_timeline

REGIONS = {'dense.b.r.v1': {'J': 2}}
LINK, TRANSPORT = 2, {'boundary': 57.0, 'lock': 0.0, 'dma': 0.0}
GROUP = '{"flags": 1}'
FINGERPRINTS = {'k.cpp': 'f1', 'other.cpp': 'f9'}  # of each source of the kernel's folder (`source_fingerprints`)
MODEL = f'dense.b.r.v1 single {GROUP}'


def _loop(trips, items, hardware=False):
    """A loop of `trips` around `items`, as the compiler keeps it: one of one trip is no loop, its body in place."""
    return items if trips == 1 else [{'hardware': hardware, 'trips': trips, 'items': items}]


def _plan(Z, J, Kt, role='single', inlined=False):
    """Rows (Z) around columns (J) around a hardware loop of k steps (Kt); a first kernel hands on 8 words after each
    row and column. Its issue cycles: 10 + Z (5 + J (7 + 8 writes + 3 Kt))."""
    column = [7, *(['write'] * 8 if role == 'first' else []), *_loop(Kt, [3], hardware=True)]
    root = {'hardware': False, 'trips': 1, 'items': [10 + 74 * inlined, *_loop(Z, [5, *_loop(J, column)])]}
    return {**root, 'inlined': True} if inlined else root


def _cycles(Z, J, Kt, role='single'):
    return 10 + Z * (5 + J * (7 + 8 * (role == 'first') + 3 * Kt))


def _record(Z, J, Kt, role='single', design='d'):
    return {
        'design': design,
        'part': 'xcvc1902-vsva2197-2MP-e-S',
        'generation': 'AIE',
        'compiler': 'C1',
        'variant': 'dense.b.r.v1',
        'kernel': 'k',
        'source': 'k.cpp',
        'fingerprint': 'f1',
        'space': {'choice': {}, 'point': {'Z': Z, 'J': J, 'Kt': Kt}, 'length': 1},
        'role': role,
        'group': GROUP,
        'coordinate': f'{{"Z": {Z}, "J": {J}, "Kt": {Kt}}}',
        'features': {'Z': Z, 'J': J, 'Kt': Kt},
        'trips': [Z, J, Kt],
        'plan': _plan(Z, J, Kt, role),
        'static': _cycles(Z, J, Kt, role),
        'wrapper': 74,
        'cycles': None,
    }


def _simulated(Z, J, Kt, stall):
    record = _record(Z, J, Kt, design='simulated')
    return {**record, 'cycles': record['static'] * (1 + stall)}


def _calibration(roles=('single',)):
    grid = [_record(Z, J, Kt, role) for role in roles for Z in (1, 2) for J in range(1, 7) for Kt in range(4, 13, 2)]
    return grid + [_simulated(1, 2, 4, 0.0), _simulated(2, 4, 8, 0.1), _simulated(2, 6, 12, 0.2)]


def _proxy(records, regions=REGIONS):
    return KernelProxy.calibrate(records, regions, LINK, TRANSPORT)


def _spec(Z, J, Kt, group=GROUP, defaults=None):
    """A kernel of `dense.b.r.v1` as `KernelProxy.cost` reads it (`specialization.KernelSpecialization`)."""
    return SimpleNamespace(
        variant_id='dense.b.r.v1',
        kernel='k',
        template='t',
        group=group,
        features={'Z': Z, 'J': J, 'Kt': Kt},
        trips=(Z, J, Kt),
        defaults=defaults or {},
    )


@pytest.fixture(autouse=True)
def _sources(monkeypatch):
    monkeypatch.setattr(proxy_module, 'source_fingerprints', lambda kernel, template: FINGERPRINTS)


def test_the_proxy_counts_an_unseen_kernels_schedule_with_its_groups_stall_and_band(tmp_path):
    _proxy(_calibration()).save(tmp_path / 'proxy.json')
    proxy = KernelProxy.load(tmp_path / 'proxy.json')
    cost = proxy.cost(_spec(2, 5, 9), 'single')
    issue = _cycles(2, 5, 9)
    assert cost.refusal is None and cost.wrapper == 74 and cost.cascade is None
    assert cost.cycles == pytest.approx(issue * 1.1)
    assert cost.low == pytest.approx(issue) and cost.high == pytest.approx(issue * 1.2)


def test_a_schedule_extends_beyond_the_trips_it_was_calibrated_at():
    """Each loop's trips and each body's bundles are affine in the trips: a template holds past its kernels, along
    each loop whose trips its kernels vary."""
    proxy = _proxy(_calibration())
    for Z, J, Kt in ((2, 4, 14), (2, 9, 8), (2, 12, 30)):
        assert proxy.cost(_spec(Z, J, Kt), 'single').cycles == pytest.approx(_cycles(Z, J, Kt) * 1.1)


def _unrolled(Z, J, Kt, design='d', stall=None):
    """Rows (Z) around a body the code unrolls over J columns of Kt steps: 10 + Z (5 + 2 J Kt)."""
    static = 10 + Z * (5 + 2 * J * Kt)
    plan = {'hardware': False, 'trips': 1, 'items': [10, *_loop(Z, [5 + 2 * J * Kt])]}
    cycles = None if stall is None else static * (1 + stall)
    return {**_record(Z, J, Kt, design=design), 'plan': plan, 'static': static, 'cycles': cycles}


def test_a_body_unrolled_over_two_extents_grows_with_their_product():
    """No affine term fits a body unrolled over J columns of Kt steps: the template takes their product, and holds
    past its kernels along both."""
    records = [_unrolled(Z, J, Kt) for Z in (1, 2) for J in range(1, 7) for Kt in range(4, 13, 2)]
    proxy = _proxy([*records, _unrolled(2, 4, 8, 'simulated', 0.1)])
    for Z, J, Kt in ((2, 5, 9), (2, 9, 20), (2, 12, 30)):
        assert proxy.cost(_spec(Z, J, Kt), 'single').cycles == pytest.approx((10 + Z * (5 + 2 * J * Kt)) * 1.1)


def test_a_chain_kernels_cascade_words_and_access_pattern_are_learned_from_its_compiled_kernels():
    """A first kernel writes 8 words a column after its 22 cycles of row and column setup, and ends on a column's k
    steps: its words and the cycles after its last write follow its trips, past those calibrated too."""
    proxy = _proxy(_calibration(roles=('single', 'first')))
    for Z, J, Kt in ((2, 5, 9), (2, 9, 20)):
        cost = proxy.cost(_spec(Z, J, Kt), 'first')
        assert cost.cascade == (8 * Z * J, 22.0, 0, 3.0 * Kt)
        assert cost.cycles == pytest.approx(_cycles(Z, J, Kt, 'first') * 1.1)


def test_the_proxy_refuses_what_it_was_not_calibrated_for():
    proxy = _proxy(_calibration())
    cost = proxy.cost(_spec(2, 1, 8), 'single')
    assert cost.cycles is None and 'below the calibrated region (J=1 < 2)' in cost.refusal
    assert 'no cost model for last' in proxy.cost(_spec(2, 4, 8), 'last').refusal
    with pytest.raises(ValueError, match='simulated alone'):
        _proxy([r for r in _calibration() if r['cycles'] is None])
    # a cost descriptor counting other loops or features than when it was calibrated: no fingerprint covers it
    spec = _spec(2, 5, 9)
    for changed in ({'trips': (2, 5)}, {'features': {**spec.features, 'X': 4}}):
        assert 'descriptor' in proxy.cost(SimpleNamespace(**{**vars(spec), **changed}), 'single').refusal


def test_a_fit_giving_no_cycles_is_refused(monkeypatch):
    """A fit carried to trips far below its kernels can give no positive cycles: that is no estimate, which the
    analytic one then stands in for."""
    proxy = _proxy(_calibration())
    monkeypatch.setattr(proxy_module, '_issue', lambda model, trips: (-948.0, ''))
    cost = proxy.cost(_spec(2, 5, 9), 'single')
    assert cost.cycles is None and 'their fit gives -948 cycles at loop trips' in cost.refusal


def test_each_loop_the_compiler_drops_at_one_trip_makes_its_own_schedule():
    """A row or column loop of one trip is no loop: its body runs in place, another loop structure. The proxy learns
    the trips that decide it from the loop plans, and each schedule counts its own kernels exactly."""
    proxy = _proxy(_calibration(), regions={'dense.b.r.v1': {}})
    model = proxy.models[MODEL]
    assert model['thresholds'] == [2, 2, 1] and len(model['schedules']) == 4
    for Z, J in ((1, 1), (1, 5), (2, 1), (2, 5)):
        assert proxy.cost(_spec(Z, J, 9), 'single').cycles == pytest.approx(_cycles(Z, J, 9) * 1.1)


def test_a_class_no_kernel_was_calibrated_in_takes_the_nearest_kernels_schedule():
    proxy = _proxy(_calibration())
    proxy.models[MODEL]['classes'].clear()
    assert proxy.cost(_spec(2, 5, 9), 'single').cycles == pytest.approx(_cycles(2, 5, 9) * 1.1)


def test_a_schedule_the_compiler_inlines_counts_its_wrapper_with_it():
    """From J = 4 the compiler inlines run into its wrapper, whose 74 bundles the count then holds: such a schedule
    adds no wrapper apart, so a call costs the same either way."""

    def kernel(Z, J, Kt):
        record = _record(Z, J, Kt)
        if J < 4:
            return record
        plan = _plan(Z, J, Kt, inlined=True)
        return {**record, 'plan': plan, 'static': record['static'] + 74, 'wrapper': 0}

    records = [kernel(Z, J, Kt) for Z in (1, 2) for J in range(2, 7) for Kt in range(4, 13, 2)]
    records.append({**kernel(1, 2, 4), 'design': 'simulated', 'cycles': kernel(1, 2, 4)['static']})
    proxy = _proxy(records)
    assert proxy.models[MODEL]['thresholds'][1] == 4
    for J in (3, 5):
        cost = proxy.cost(_spec(2, J, 9), 'single')
        assert cost.wrapper == (74 if J < 4 else 0)
        assert cost.cycles + cost.wrapper == pytest.approx(_cycles(2, J, 9) + 74)


def test_a_schedule_of_too_few_kernels_takes_the_groups_fallback_fit():
    """Two kernels whose columns run in a hardware loop are too few for a template: their trips take the fit of the
    group's issue cycles over the trips, exact here as the cycles are such a product."""

    def kernel(Z, J, Kt):
        record = _record(Z, J, Kt)
        if (Z, J) != (2, 6):
            return record
        plan = _plan(Z, J, Kt)
        plan['items'][1]['items'][1]['hardware'] = True  # the column loop, as a hardware loop
        return {**record, 'plan': plan}

    records = [kernel(Z, J, Kt) for Z in (1, 2) for J in range(2, 7) for Kt in range(4, 13, 2)]
    records = [r for r in records if r['trips'][:2] != [2, 6] or r['trips'][2] in (4, 6)] + _calibration()[-3:]
    proxy = _proxy(records)
    rare = [s for s in proxy.models[MODEL]['schedules'] if s['kernels'] < proxy_module.MIN_KERNELS]
    assert len(rare) == 1 and rare[0]['positions'] is None
    assert proxy.cost(_spec(2, 6, 10), 'single').cycles == pytest.approx(_cycles(2, 6, 10) * 1.1)


def test_a_schedule_whose_loop_peels_by_its_body_takes_a_fit_of_its_issue_cycles():
    """The compiler pipelines the column loop, its k steps unrolled, peeling two columns into the row where the body
    is short: no template holds the loop's trips, but the issue cycles stay the trips' product, which the schedule's
    direct fit holds, at trips no kernel was calibrated at too."""

    def kernel(Z, J, Kt):
        peeled, body = 2 if Kt < 8 else 0, 7 + 3 * Kt
        column = {'hardware': True, 'trips': J - peeled, 'items': [body]}
        plan = {
            'hardware': False,
            'trips': 1,
            'items': [10, {'hardware': False, 'trips': Z, 'items': [5 + peeled * body, column]}],
        }
        return {**_record(Z, J, Kt), 'plan': plan}

    records = [kernel(Z, J, Kt) for Z in (2, 3) for J in range(4, 10) for Kt in range(4, 13, 2)]
    proxy = _proxy(records + _calibration()[-3:])
    (schedule,) = [s for s in proxy.models[MODEL]['schedules'] if s['kernels'] == len(records)]
    assert schedule['direct'] is not None
    for Z, J, Kt in ((2, 5, 6), (3, 7, 9)):
        assert proxy.cost(_spec(Z, J, Kt), 'single').cycles == pytest.approx(_cycles(Z, J, Kt) * 1.1)


def test_a_kernel_costs_the_same_in_any_chain_and_calibration_fails_if_it_did_not():
    records = _calibration(roles=('single', 'first'))
    first = next(r for r in records if r['role'] == 'first')
    again = {**first, 'design': 'wider layer'}  # the same kernel, compiled in a layer of more chains
    assert _proxy([*records, again]).models == _proxy(records).models
    with pytest.raises(ValueError, match='compiled to two kernels: d, wider layer'):
        _proxy([*records, {**again, 'static': again['static'] + 1}])
    wrong = _plan(*first['trips'], 'first')
    wrong['items'].append('write')  # one more word handed on
    with pytest.raises(ValueError, match='moves other cascade words in wider layer'):
        _proxy([*records, {**again, 'plan': wrong}])


def test_a_middle_kernel_reads_ahead_then_passes_each_word_on_as_it_reads_another():
    events = cascade_timeline(100.0, words=4, lead=10.0, ahead=2, tail=6.0, reads=True, writes=True)
    assert [kind for _, kind in events] == ['read'] * 3 + ['write', 'read'] + ['write'] * 3 + ['end']
    assert sum(active for active, _ in events) == 100.0
    assert events[0] == (11.0, 'read') and events[-1] == (6.0, 'end')
    short = cascade_timeline(10.0, words=4, lead=8.0, ahead=0, tail=8.0, reads=False, writes=True)
    assert sum(active for active, _ in short) == 10.0 and short[0] == (4.0, 'write')


def test_a_kernel_is_refused_once_what_its_group_was_compiled_from_changes(monkeypatch):
    """Its source's fingerprint -- its headers, options and parameter template with it -- changing: no estimate.
    Another source of its folder changing: the same kernels, the same estimate."""
    proxy = _proxy(_calibration())
    monkeypatch.setattr(
        proxy_module, 'source_fingerprints', lambda kernel, template: {**FINGERPRINTS, 'other.cpp': 'f8'}
    )
    assert proxy.cost(_spec(2, 4, 8), 'single').refusal is None
    monkeypatch.setattr(proxy_module, 'source_fingerprints', lambda kernel, template: {**FINGERPRINTS, 'k.cpp': 'f2'})
    changed = proxy.cost(_spec(2, 4, 8), 'single').refusal
    assert 'k/k.cpp, its headers, options or parameter template changed' in changed


def test_a_parameter_added_since_calibration_keeps_it_at_its_default():
    """Kernels calibrated before a parameter existed ran as its declared default: a kernel holding it shares their
    estimate, one holding another value was never calibrated."""
    proxy = _proxy(_calibration())
    at_default = _spec(2, 4, 8, group='{"flags": 1, "pooled": false}', defaults={'pooled': False})
    assert proxy.cost(at_default, 'single').cycles == proxy.cost(_spec(2, 4, 8), 'single').cycles
    other = _spec(2, 4, 8, group='{"flags": 1, "pooled": true}', defaults={'pooled': False})
    assert 'calibrated before its parameters pooled=True' in proxy.cost(other, 'single').refusal
    undeclared = _spec(2, 4, 8, group='{"flags": 1, "pooled": false}')
    assert 'calibrated before its parameters pooled=False' in proxy.cost(undeclared, 'single').refusal


def test_a_group_whose_kernels_were_compiled_from_two_sources_is_refused():
    records = _calibration()
    records[0] = {**records[0], 'source': 'other.cpp', 'fingerprint': 'f9'}
    with pytest.raises(ValueError, match='selects the source'):
        _proxy(records)
