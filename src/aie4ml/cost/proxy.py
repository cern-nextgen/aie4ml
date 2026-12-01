"""A compile-free estimate of a kernel's cycles per call: per code group and cascade role, the schedule the compiler
gives the kernel's loop trips, and that schedule's issue cycles counted as the listing reader counts them; plus the
group's stall share from simulated single kernels and the schedule's wrapper cycles. Each estimate carries the
empirical range of held-out calibration kernels -- evidence, not a bound -- and anything below the calibrated region,
or outside the calibrated groups or target, is refused with its reason. So is a kernel no longer compiled from what its
group's kernels were: the source file the compiler built them from, with its headers, options and parameter template
(aie4ml.cost.specialization). A kernel parameter added since keeps the calibration where it holds its declared
default, which the kernels calibrated before it ran as.

The compiler's schedule of a kernel -- its loop structure, the loops of one trip it drops, whether it inlines run into
its wrapper -- is a decision of its loop trips (`CostDescriptor.trips`), learned from the compiled kernels' loop plans:
a loop class (`loop_class`) is each trip below its loop's threshold as itself and from there on the threshold, and
whether it is a power of two; each group and role learns its thresholds so that every class holds one loop structure
(`_thresholds`). A kernel takes its class's schedule, or, of a class no kernel was calibrated in, the schedule of the
nearest calibrated kernel. A schedule is a template of the plan: every loop's trips and every body's bundles the
simplest exact function of the trips, affine where one fits and else with products of two (a body unrolled over a
loop's extent) (`_template`), so a schedule's kernels share its cycles at any trips; a schedule of fewer kernels
than that takes the group's fallback fit over the trips (`_fallback_terms`). Where the compiler pipelines a loop by
its body's size, peeling iterations into the code around it, no template holds the plan, though its issue cycles stay
smooth: a schedule whose template misses its own kernels by more than `DIRECT_MISS` takes a fit of its issue cycles
over products of up to three trips where that misses them by less (`_direct`). An inlined schedule counts the
wrapper's bundles with run's (`listing.loop_plan`) and adds no wrapper cycles apart.

A kernel's cost reads only its own features, trips and role; its chains' length and number are the graph's. For
chains, `cascade_timeline` lays its cycles around its cascade accesses as its schedule places them: the cycles before
its first access and after its last, and the words a middle kernel reads before writing its first -- positions of the
template too, else its schedule's kernels' median (`_access`). The artifact also holds the target's fitted cascade
link latency and handoff setups (aie4ml.cost.design).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..device_catalog import lookup_device
from .chain import Timeline, timeline
from .listing import Loop, LoopPlan
from .specialization import source_fingerprints

SCHEMA_VERSION = 13
FOLDS = 5
QUANTILES = (0.05, 0.95)
MIN_KERNELS = 4  # a schedule's kernels its template needs; a rarer schedule's kernels take the group's fallback
DIRECT_MISS = 0.05  # a template's largest miss of its own kernels' issue cycles past which `_direct` fits them


@dataclass(frozen=True)
class KernelCost:
    """Cycles per call (own stalls included, wrapper apart) with their empirical range and, in a chain, its cascade
    words and access pattern (`cascade_timeline`); all None, with the `refusal`, when there is no estimate."""

    cycles: Optional[float]
    low: Optional[float]
    high: Optional[float]
    wrapper: Optional[int]
    cascade: Optional[Tuple[int, float, int, float]]  # words, lead, ahead, tail
    refusal: Optional[str] = None


@dataclass(frozen=True)
class KernelProxy:
    part: str
    generation: str
    compiler: str  # the AIE compiler release the calibration kernels were compiled with
    params: Dict[str, List[str]]  # variant id -> every kernel parameter its code groups were calibrated by
    regions: Dict[str, Dict[str, int]]  # variant id -> the least value of each feature it was calibrated from
    stalls: Dict[str, List[float]]  # 'variant group' -> lowest, median and highest stall share simulated
    # 'variant role group' -> what its kernels were compiled from (`_compiled`), its loops' thresholds, each loop
    # class's schedule, the calibrated trips and their schedules, the schedules (`_fit`), the fallback fit and the
    # cascade words' fit over the features
    models: Dict[str, Dict]
    residuals: Dict[str, List[float]]  # variant id -> relative error quantiles of left-out kernels
    link_latency: int  # cycles from a cascade word's write to its earliest unstalled read (aie4ml.cost.chain.Link)
    transport: Dict[str, float]  # the setup of each kind of handoff: boundary, lock, dma (`design.Transport`)

    def cost(self, spec, role: str) -> KernelCost:
        """The cost of the `role` kernel of `spec` (`specialization.KernelSpecialization`)."""
        variant, features, trips = spec.variant_id, spec.features, spec.trips
        refusal, model, issue = None, None, None
        if variant not in self.params:
            refusal = f'{variant} has no cost model for {self.generation} and compiler {self.compiler}.'
        else:
            group, refusal = self._group(spec)
            model = None if group is None else self.models.get(_model(variant, role, group))
            if refusal is None and model is None:
                refusal = f'no cost model for {role} kernels of {variant} {group}.'
        if refusal is None:
            refusal = _recompiled(spec, model)
        if refusal is None and (  # the descriptor (cost.variants), which no fingerprint covers, changed since
            len(trips) != len(model['thresholds'])
            or not set(self.regions[variant]) <= set(features)
            or (model['words'] is not None and len(model['words']) != len(_terms(features)))
        ):
            refusal = f'{variant}: its cost descriptor counts other loops or features than it was calibrated with.'
        if refusal is None:
            below = [
                f'{n}={features[n]} < {least}' for n, least in self.regions[variant].items() if features[n] < least
            ]
            if below:
                refusal = f'below the calibrated region ({", ".join(below)}).'
        if refusal is None:
            issue, why = _issue(model, trips)
            at = f'loop trips {tuple(trips)} of {role} kernels of {variant}'
            if issue is None:
                refusal = f'no cost model for {at}: {why}.'
            elif issue <= 0:  # a fit carried past the kernels it was made of
                refusal = f'their fit gives {issue:.0f} cycles at {at}.'
        if refusal is None and role != 'single' and model['words'] is None:
            refusal = f'{role} kernels of {variant}: their cascade words are no product of their features.'
        if refusal is not None:
            return KernelCost(None, None, None, None, None, refusal)
        schedule = model['schedules'][_schedule(model, trips)]
        least, stall, most = self.stalls[_group(variant, group)]
        low, high = self.residuals[variant]
        cascade = None
        if role != 'single':
            words = round(float(np.dot(model['words'], _terms(features))))
            cascade = (words, *_shape(schedule, trips, words))
        return KernelCost(
            issue * (1 + stall),
            issue * (1 + low) * (1 + least),
            issue * (1 + high) * (1 + most),
            schedule['wrapper'],
            cascade,
        )

    @classmethod
    def calibrate(
        cls,
        records: Sequence[Mapping],
        regions: Mapping[str, Mapping[str, int]],
        link_latency: int,
        transport: Mapping[str, float],
        exclude: Collection[str] = (),
    ) -> 'KernelProxy':
        """Fit from calibration records (one per compiled kernel), each variant's region and the target's fitted link
        latency and handoff setups; no estimate in the `exclude` loop classes (`class_key`)."""
        records = [r for r in records if r['group'] is not None and r['static'] is not None]
        targets = {(r['part'], r['generation'], r['compiler']) for r in records}
        if len(targets) != 1:
            raise ValueError(f'calibration records span {len(targets)} targets, not one: {sorted(targets)}')
        names: Dict[str, set] = defaultdict(set)
        compiled: Dict[tuple, Mapping] = {}
        words: Dict[tuple, int] = {}
        for r in records:
            names[r['variant']].update(json.loads(r['group']))
            key = (r['variant'], r['role'], r['coordinate'])
            if _kernel(compiled.setdefault(key, r)) != _kernel(r):
                raise ValueError(f'{" ".join(key)} compiled to two kernels: {compiled[key]["design"]}, {r["design"]}.')
            if words.setdefault(key, _cascade_words(r)) != _cascade_words(r):
                raise ValueError(f'{" ".join(key)} moves other cascade words in {r["design"]} than elsewhere.')
        params = {variant: sorted(found) for variant, found in names.items()}
        stalls = defaultdict(list)
        for r in records:
            if r['cycles'] is not None and r['role'] == 'single':
                stalls[_group(r['variant'], r['group'])].append(r['cycles'] / r['static'] - 1)
        regions = {variant: dict(regions[variant]) for variant in params}
        inside = [
            {**r, 'words': words[(r['variant'], r['role'], r['coordinate'])]}
            for r in compiled.values()
            if all(r['features'][name] >= least for name, least in regions[r['variant']].items())
        ]
        members = defaultdict(list)
        for r in compiled.values():
            members[_model(r['variant'], r['role'], r['group'])].append(r)
        models = {}
        for key, model in _fit(inside).items():
            excluded = sorted(c for c in model['classes'] if class_key(key, c) in exclude)
            models[key] = {**_compiled(members[key]), **model, 'excluded': excluded}
        for key in models:
            variant, _, group = key.split(' ', 2)
            if _group(variant, group) not in stalls:
                raise ValueError(f'{key}: no kernel of its group was simulated alone to measure its stalls.')
        residuals = {}
        for variant in params:
            errors = []
            for fold in range(FOLDS):
                train = _fit([r for r in inside if r['variant'] == variant and _fold(r) != fold])
                for r in inside:
                    if r['variant'] == variant and _fold(r) == fold:
                        held = static(train, r)
                        if held is not None:
                            errors.append(held / r['static'] - 1)
            if errors:
                residuals[variant] = [float(np.quantile(errors, q)) for q in QUANTILES]
        # a variant no held-out kernel ranges the error of has no estimate: too few kernels in its region
        unvalidated = set(params) - set(residuals)
        models = {key: model for key, model in models.items() if key.split(' ', 1)[0] not in unvalidated}
        params = {variant: found for variant, found in params.items() if variant not in unvalidated}
        stalls = {key: [min(v), float(np.median(v)), max(v)] for key, v in stalls.items()}
        ((part, generation, compiler),) = targets
        part = lookup_device(part)['Part']  # the catalog's name for it, as a platform resolves to it
        return cls(
            part,
            generation,
            compiler,
            params,
            regions,
            stalls,
            models,
            residuals,
            int(link_latency),
            dict(transport),
        )

    def _group(self, spec) -> Tuple[Optional[str], Optional[str]]:
        """The kernel's code group as calibration knew its parameters, or why there is none: a parameter added since
        must hold its declared default (`KernelSpecialization.defaults`), which the kernels calibrated before it ran
        as."""
        group, known = json.loads(spec.group), set(self.params[spec.variant_id])
        added = [path for path in sorted(set(group) - known) if spec.defaults.get(path, _NONE) != group[path]]
        if added:
            values = ', '.join(f'{path}={group[path]!r}' for path in added)
            return None, f'{spec.variant_id} was calibrated before its parameters {values}: calibrate them.'
        return json.dumps({path: value for path, value in group.items() if path in known}, sort_keys=True), None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)  # the first generation calibrated starts the artifacts
        path.write_text(json.dumps({'schema': SCHEMA_VERSION, **asdict(self)}, sort_keys=True) + '\n')

    @classmethod
    def load(cls, path: Path) -> 'KernelProxy':
        data = json.loads(path.read_text())
        if data.pop('schema') != SCHEMA_VERSION:
            raise ValueError(f'{path} holds a cost model of another schema version.')
        return cls(**data)


_NONE = object()  # no declared default


def _recompiled(spec, model: Mapping) -> Optional[str]:
    """Why the kernel is not compiled from what its group's calibrated kernels were (`_compiled`), or None."""
    source = model['source']
    if source_fingerprints(spec.kernel, spec.template).get(source) != model['fingerprint']:
        return (
            f'{spec.variant_id}: {spec.kernel}/{source}, its headers, options or parameter template changed since its '
            'cost model was calibrated.'
        )
    return None


def _compiled(members: Sequence[Mapping]) -> Dict:
    """What a code group's calibrated kernels of one role were compiled from: the source the compiler built them
    from and its fingerprint (`specialization.compiled_from`), one for all of them."""
    built = {(r['source'], r['fingerprint']) for r in members}
    if len(built) != 1:
        raise ValueError(
            f'{_model(members[0]["variant"], members[0]["role"], members[0]["group"])}: its kernels were compiled '
            f'from {sorted(built)}: a parameter its descriptor leaves out of the group selects the source.'
        )
    ((source, fingerprint),) = built
    return {'source': source, 'fingerprint': fingerprint}


def cascade_timeline(
    cycles: float, words: int, lead: float, ahead: int, tail: float, reads: bool, writes: bool
) -> Timeline:
    """One call of a kernel of a cascade chain: `lead` cycles before its first cascade access and `tail` after its
    last, an access a cycle and the rest evenly between; a middle kernel reads `ahead` words before writing the first,
    then writes each in the bundle reading the one `ahead` on. Lead and tail shrink alike to fit a shorter call."""
    if reads and writes:
        slots = [('read',)] * ahead + [('read', 'write')] * (words - ahead) + [('write',)] * ahead
    else:
        slots = [('read',) if reads else ('write',)] * words
    if not slots:
        return [(cycles, 'end')]
    spare = max(cycles - len(slots), 0.0)
    if lead + tail > spare:
        lead, tail = lead * spare / (lead + tail), tail * spare / (lead + tail)
    gap = (spare - lead - tail) / max(1, len(slots) - 1)
    events: Timeline = []
    before = lead
    for slot in slots:
        events += [(before + 1, slot[0]), *((0.0, kind) for kind in slot[1:])]
        before = gap
    return events + [(tail, 'end')]


def loop_class(trips: Sequence[int], thresholds: Sequence[int]) -> str:
    """A kernel's loop class: each loop's trip count below its threshold; from there on the threshold, and whether
    the count is a power of two, as the compiler then addresses its strides by shifts (a column loop's tail took 14
    bundles a trip, else 20)."""
    return json.dumps(
        [
            int(trip) if trip < threshold else f'{threshold}+' + ('p2' if trip & (trip - 1) == 0 else '')
            for trip, threshold in zip(trips, thresholds)
        ]
    )


def class_key(model: str, loop: str) -> str:
    """A loop class's name in `KernelProxy.calibrate`'s `exclude`."""
    return f'{model} {loop}'


def static(models: Mapping[str, Mapping], record: Mapping) -> Optional[float]:
    """The issue cycles `models` estimate for a kernel of its group, role and trips; None where they have none."""
    model = models.get(_model(record['variant'], record['role'], record['group']))
    return None if model is None else _issue(model, record['trips'])[0]


def _issue(model: Mapping, trips: Sequence[int]) -> Tuple[Optional[float], str]:
    """A kernel's issue cycles from its schedule's direct fit or template, or the group's fallback fit; None, and why,
    where its loop class was left out at calibration or its schedule has none."""
    if loop_class(trips, model['thresholds']) in model.get('excluded', ()):
        return None, 'its loop class missed the calibration gate'
    schedule = model['schedules'][_schedule(model, trips)]
    if schedule['direct'] is not None:
        return float(np.dot(schedule['direct'], _direct_terms(trips))), ''
    if schedule['positions'] is not None:
        return float(_templated(schedule['skeleton'], schedule['positions'], trips)), ''
    if model['fallback'] is not None:
        return float(np.dot(model['fallback'], _fallback_terms(trips))), ''
    return None, f'its schedule took {schedule["kernels"]} calibration kernels, too few to fit'


def _schedule(model: Mapping, trips: Sequence[int]) -> int:
    """The schedule of the kernel's loop class; of a class no kernel was calibrated in, the nearest calibrated
    kernel's of the loops it drops (`_near`)."""
    known = model['classes'].get(loop_class(trips, model['thresholds']))
    if known is not None:
        return known
    ones, at = [t == 1 for t in trips], _near(trips)
    seen = [(trips_, schedule) for *trips_, schedule in model['seen']]
    alike = [(t, s) for t, s in seen if [x == 1 for x in t] == ones] or seen
    return min(alike, key=lambda found: (float(np.linalg.norm(_near(found[0]) - at)), found[1]))[1]


def _near(trips: Sequence[int]) -> np.ndarray:
    """Trips as the nearest calibrated kernel is found by: their scale, and the counts the compiler schedules apart."""
    return np.array([f for t in trips for f in (math.log2(t), 4 * (t == 1), 4 * (t == 2), 4 * (t == 3), 2 * (t % 2))])


def _fit(records: Sequence[Mapping]) -> Dict[str, Dict]:
    """Per variant, role and group: its loops' thresholds (`_thresholds`), each class's schedule (the most of its
    kernels'), the calibrated trips and their schedules, the schedules -- the loop structure and the loops of one trip,
    each with its template where it took `MIN_KERNELS` kernels (`_template`) and its wrapper cycles -- the fallback fit
    and the cascade words' fit. A group and role whose loop structure the trips do not tell has no model."""
    groups = defaultdict(list)
    for r in records:
        groups[_model(r['variant'], r['role'], r['group'])].append(r)
    models = {}
    for key, members in groups.items():
        thresholds = _thresholds(members)
        if thresholds is None:
            continue
        by = defaultdict(list)
        for r in members:
            by[_schedule_of(r)].append(r)
        names = sorted(by)
        schedules = []
        for name in names:
            wrappers = sorted({r['wrapper'] for r in by[name]})
            if len(wrappers) != 1:
                raise ValueError(f'{key} {name}: wrapper cycles vary within one schedule: {wrappers}.')
            skeleton, positions = _skeleton(by[name][0]['plan']), _template(by[name])
            accesses = [_access(r) for r in by[name] if r['role'] != 'single']
            schedules.append(
                {
                    'schedule': name,
                    'skeleton': skeleton,
                    'positions': positions,
                    'direct': _direct(by[name], skeleton, positions),
                    'access': [float(v) for v in np.median(accesses, axis=0)] if accesses else None,
                    'wrapper': wrappers[0],
                    'kernels': len(by[name]),
                }
            )
        index = {name: i for i, name in enumerate(names)}
        classes = defaultdict(Counter)
        for r in members:
            classes[loop_class(r['trips'], thresholds)][index[_schedule_of(r)]] += 1
        models[key] = {
            'thresholds': list(thresholds),
            'classes': {c: found.most_common(1)[0][0] for c, found in classes.items()},
            'seen': [list(s) for s in sorted({(*r['trips'], index[_schedule_of(r)]) for r in members})],
            'schedules': schedules,
            'fallback': _fallback(members),
            'words': _words(members),
        }
    return models


def _schedule_of(record: Mapping) -> str:
    """A compiled kernel's schedule: its loop structure (`_structure`) and which of its loops run one trip."""
    return json.dumps([_structure(record['plan']), [t == 1 for t in record['trips']]])


def _basis(trips: Sequence[int]) -> List[float]:
    """What a plan's trips and bundles are functions of: affine terms -- 1, each loop's trips, and their halves, a
    loop the compiler unrolled by two running half the trips -- then each two loops' product, a body the code unrolls
    over one loop's extent inside another's."""
    t = [float(v) for v in trips]
    return [1.0, *t, *(float(v // 2) for v in trips), *(a * b for a, b in itertools.combinations(t, 2))]


def _positions(plan: Mapping) -> List[int]:
    """A plan in pre-order: the root's own bundles, then per loop its trips and own bundles."""
    out = []

    def walk(loop: Loop) -> None:
        out.append(loop.bundles())
        for child in loop.children:
            out.append(child.trips)
            walk(child)

    walk(Loop.from_record(plan))
    return out


def _skeleton(plan: Mapping) -> Dict:
    """A plan's loop nesting and kinds, without trips or bundles."""
    return {'hardware': plan['hardware'], 'loops': [_skeleton(i) for i in plan['items'] if isinstance(i, dict)]}


def _access(record: Mapping) -> List[int]:
    """A chain kernel's cascade access pattern: cycles before its first access, words it reads before writing its
    first (a middle kernel's), cycles after its last access."""
    line = timeline(LoopPlan(Loop.from_record(record['plan']), conditional=False), 0.0)
    kinds = [kind for _, kind in line]
    ahead = kinds.index('write') if kinds[0] == 'read' and 'write' in kinds else 0
    return [int(line[0][0]) - 1, ahead, int(line[-1][0])]


def _shape(schedule: Mapping, trips: Sequence[int], words: int) -> Tuple[float, int, float]:
    """A chain kernel's access pattern (`_access`) at its trips: its schedule template's last positions, else the
    median of its schedule's kernels."""
    if schedule['positions'] is None:
        lead, ahead, tail = schedule['access']
    else:
        lead, ahead, tail = np.asarray(schedule['positions'])[-3:] @ np.asarray(_basis(trips))
    return max(float(lead), 0.0), min(max(round(float(ahead)), 0), words), max(float(tail), 0.0)


def _templated(skeleton: Mapping, positions: Sequence[Sequence[float]], trips: Sequence[int]) -> int:
    """The issue cycles a schedule's template (`_template`) gives a kernel of its trips."""
    values = np.rint(np.asarray(positions) @ np.asarray(_basis(trips))).astype(int)
    return _rebuild(skeleton, [int(v) for v in values])


def _rebuild(skeleton: Mapping, values: Sequence[int]) -> int:
    """The issue cycles of the plan `skeleton` holds at `values` (`_positions`)."""
    it = iter(values)

    def build(node: Mapping, depth: int, trips: int) -> Loop:
        loop = Loop(depth, node['hardware'], trips, [next(it)])
        for child in node['loops']:
            loop.items.append(build(child, depth + 1, max(0, next(it))))
        return loop

    return build(skeleton, 0, 1).cycles()


def _template(members: Sequence[Mapping]) -> Optional[List[List[float]]]:
    """Each plan position of a schedule's kernels as the fewest basis terms (`_basis`) that fit it exactly, of more
    kernels than terms: a constant, else affine in one term, else in two; else in up to three, products among them;
    else the least-squares fit of the affine terms. None for fewer than `MIN_KERNELS` kernels."""
    if len(members) < MIN_KERNELS:
        return None
    a = np.array([_basis(r['trips']) for r in members])
    y = np.array([_positions(r['plan']) + (_access(r) if r['role'] != 'single' else []) for r in members], float)
    width, affine = a.shape[1], 1 + 2 * len(members[0]['trips'])
    candidates = [()] + [c for k in (1, 2) for c in itertools.combinations(range(1, affine), k)]
    terms = range(1, width)
    candidates += [c for k in (1, 2, 3) for c in itertools.combinations(terms, k) if k == 3 or c[-1] >= affine]
    rows = []
    for column in y.T:
        for extra in candidates:
            cols = [0, *extra]
            if len(cols) >= len(members):
                continue
            fit = np.linalg.lstsq(a[:, cols], column, rcond=None)[0]
            if np.abs(a[:, cols] @ fit - column).max() < 0.5:
                break
        else:
            cols = list(range(affine))
            fit = np.linalg.lstsq(a[:, cols], column, rcond=None)[0]
        row = np.zeros(width)
        row[cols] = fit
        rows.append([round(float(v), 6) for v in row])
    return rows


def _direct_terms(trips: Sequence[int]) -> List[float]:
    """`_basis`, and each three loops' product: a body unrolled over two loops' extents inside a third."""
    t = [float(v) for v in trips]
    return [*_basis(trips), *(a * b * c for a, b, c in itertools.combinations(t, 3))]


def _direct(members: Sequence[Mapping], skeleton: Mapping, positions) -> Optional[List[float]]:
    """A schedule's issue cycles fitted over `_direct_terms`, of twice as many kernels as terms, where its template
    misses its own kernels by more than `DIRECT_MISS` and the fit misses them by less; else None."""
    terms = np.array([_direct_terms(r['trips']) for r in members])
    if positions is None or len(members) < 2 * terms.shape[1]:
        return None
    issue = np.array([r['static'] for r in members], float)
    templated = np.array([_templated(skeleton, positions, r['trips']) for r in members])
    fit = np.linalg.lstsq(terms, issue, rcond=None)[0]
    worst = np.abs(templated / issue - 1).max()
    if worst <= DIRECT_MISS or np.abs(terms @ fit / issue - 1).max() >= worst:
        return None
    return [round(float(v), 9) for v in fit]


def _fallback_terms(trips: Sequence[int]) -> List[float]:
    """The fallback fit's terms: every product of per loop 1, its trips, and whether they are one, two, three, odd."""
    per_loop = [(1, t, t == 1, t == 2, t == 3, t % 2) for t in trips]
    return [float(np.prod(c)) for c in itertools.product(*per_loop)]


def _fallback(members: Sequence[Mapping]) -> Optional[List[float]]:
    """A group and role's least-squares fit of issue cycles over `_fallback_terms`, for its rare schedules."""
    a = np.array([_fallback_terms(r['trips']) for r in members])
    fit = np.linalg.lstsq(a, np.array([r['static'] for r in members], float), rcond=None)[0]
    return [round(float(v), 9) for v in fit]


def _words(members: Sequence[Mapping]) -> Optional[List[float]]:
    """The cascade words a group and role's kernels move per call as a polynomial of their features (`_terms`);
    None where they are no such product."""
    matrix = np.array([_terms(r['features']) for r in members], dtype=float)
    moved = np.array([r['words'] for r in members], float)
    fit = np.linalg.lstsq(matrix, moved, rcond=None)[0]
    return [float(v) for v in fit] if np.abs(matrix @ fit - moved).max() < 1e-6 else None


def _thresholds(members: Sequence[Mapping]) -> Optional[Tuple[int, ...]]:
    """Per loop, the least trip count from which the kernels share their loop structure (`_structure`), so each loop
    class holds one: from every loop at one (all one class), the threshold of a loop whose trips differ inside a
    class of two structures rises past the least of them, the loop splitting the most such classes first. None where
    kernels of equal trips have two structures: the trips do not tell it."""
    thresholds = [1] * len(members[0]['trips'])

    def mixed(at: Sequence[int]) -> List[str]:
        structures = defaultdict(set)
        for r in members:
            structures[loop_class(r['trips'], at)].add(_structure(r['plan']))
        return [c for c, found in structures.items() if len(found) > 1]

    while True:
        conflicts = mixed(thresholds)
        if not conflicts:
            return tuple(thresholds)
        best = None
        for loop in range(len(thresholds)):
            trips = {r['trips'][loop] for r in members if loop_class(r['trips'], thresholds) in conflicts}
            trips = {t for t in trips if t >= thresholds[loop]}
            if len(trips) < 2:
                continue
            raised = thresholds[:loop] + [min(trips) + 1] + thresholds[loop + 1 :]
            remaining = len(mixed(raised))
            if best is None or remaining < best[0]:
                best = (remaining, raised)
        if best is None:
            return None
        thresholds = best[1]


def _structure(plan: Optional[Mapping]) -> str:
    """A loop plan's structure: its loops' nesting and kinds, and whether it is the wrapper's loop around a run the
    compiler inlined (`listing.LoopPlan.record`), without trip counts or bundles."""
    if plan is None:
        return ''
    inner = ''.join(_structure(item) for item in plan['items'] if isinstance(item, dict))
    return f'{"I" if plan.get("inlined") else ""}{"H" if plan["hardware"] else "S"}({inner})'


def _terms(features: Mapping[str, int]) -> List[float]:
    """Every product of a subset of the features, the empty one (1) first."""
    names = sorted(features)
    return [
        float(math.prod(features[n] for n in subset))
        for size in range(len(names) + 1)
        for subset in itertools.combinations(names, size)
    ]


def _cascade_words(record: Mapping) -> int:
    """The cascade words a compiled kernel moves per call, the same read as written for a middle one."""
    if record['plan'] is None or record['role'] == 'single':
        return 0
    events = [kind for _, kind in timeline(LoopPlan(Loop.from_record(record['plan']), conditional=False), 0.0)]
    counts = {kind: events.count(kind) for kind in ('read', 'write') if kind in events}
    if len(set(counts.values())) > 1:
        raise ValueError(
            f'{record["design"]} {record["role"]}: reads {counts["read"]} words, writes {counts["write"]}.'
        )
    return next(iter(counts.values()), 0)


def _kernel(record: Mapping) -> tuple:
    """What a calibration kernel contributes: its group, features, static work and wrapper."""
    return (record['group'], record['features'], record['static'], record['wrapper'])


def _fold(record: Mapping) -> int:
    return int(hashlib.sha256(record['coordinate'].encode()).hexdigest(), 16) % FOLDS


def _model(variant: str, role: str, group: str) -> str:
    return f'{variant} {role} {group}'


def _group(variant: str, group: str) -> str:
    return f'{variant} {group}'
