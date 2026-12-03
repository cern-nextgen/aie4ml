"""aie4ml-calibrate: variants' cost models on a device part, from kernels it generates, compiles and measures.

    aie4ml-calibrate --target vek385_base --jobs 12 --threads 1 --only act_bits=8,weight_bits=8,out_bits=8 \\
        --variant dense.b.r.v1,matmul.v1,softmax.hccs.i8.tiled.v1

Run where Vitis is installed. Per variant it lowers every discrete choice of its op type's calibration space
(aie4ml.cost.variants) at every shape point and chain length, finding the code groups they reach; per group and chain
length it samples points far apart among those lowering accepts, inside the region, holding some out, and takes too
those an earlier run measured, held out as it held them; compiles each kernel once while what it is compiled from stands
(the evidence cache: its source, headers, options and parameter template; `Evidence.measured`), several designs to a
compile; simulates a few for stalls, once while their kernels compile to the same schedule (`Evidence.add`); adds points
where a loop class has no fit or its held-out kernels miss the `--gate`, and holds out kernels of classes no point is of
until the fit carries to them. Before any long build it checks the installed compiler's listings against the
simulator. A build past `BUILD_LIMIT` is stopped and fails as any other. After `transport.VEHICLE` it fits the
target's boundary, cascade link and handoff setups through `estimate` on simulated single kernels, chains and the
transport benchmarks (aie4ml.cost.transport); a run without it takes an earlier one's. After every variant it writes
the generation's artifact into the package (`ARTIFACTS`), so a run stopped early keeps the variants it finished.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import itertools
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import threading
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..device_catalog import resolve_device
from ..errors import BuildFailed, ConfigRefused
from ..op_impls.registry import get_op_impl_registry
from ..passes.choose_parallelism import SearchLimit
from ..utils import sanitize_identifier
from . import transport
from .costs import ARTIFACTS
from .design import SETUPS
from .estimate import estimate
from .listing import CHECKED, ScheduleUnavailable, compiler_version, loop_plan, wrapper_bundles
from .probe import compiled_kernels, run_profile
from .proxy import KernelProxy, class_key, loop_class, static
from .proxy import _model as _model_key
from .specialization import compiled_from, installed_compiler, kernel_specialization, source_fingerprints
from .variants import DESCRIPTORS
from .variants.onnx_models import digest

# What lowering raises for a model it does not build: refused, not implemented, or past the design search's limit.
UNBUILT = (ConfigRefused, NotImplementedError, SearchLimit)
ROLES = {word: role for descriptor in DESCRIPTORS.values() for word, role in descriptor.roles.items()}
FIT, VALIDATE, GROW = 16, 4, 8  # points per group and chain length: first fit and validation, and more per round
BATCH = 8  # compile-only designs a compile takes at once: 21 s a kernel, against 51 alone (AIE-MLv2)
# s a build may run before it is stopped as failed: chess's register allocation can iterate without end (AIE-ML
# attention, under 25 min alone where it converges)
BUILD_LIMIT = 2 * 3600
# Graph iterations simulated: their six output gaps hold whole periods of a pipeline whose outputs alternate every one,
# two or three samples (ping-pong buffers), so their mean is the steady interval.
ITERATIONS = 7


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--variant', required=True, help='variant ids, comma-separated, calibrated into one artifact')
    parser.add_argument('--target', required=True, help='a device part or platform of aie_devices.json')
    parser.add_argument('--region', default='', help='FEATURE=LEAST[,...]: where the compiled schedules are regular')
    parser.add_argument('--only', default='', help='CHOICE=VALUE[,...]: calibrate only models making these choices')
    parser.add_argument('--jobs', type=int, default=4, help='designs built at once')
    parser.add_argument('--threads', type=int, default=2, help='compile threads per design')
    parser.add_argument('--gate', type=float, default=0.10, help='largest relative error on validation kernels')
    parser.add_argument(
        '--rounds', type=int, default=6, help='rounds adding points; groups still over the gate are left out'
    )
    parser.add_argument('--workdir', type=Path, default=Path.home() / '.cache' / 'aie4ml' / 'calibration')
    args = parser.parse_args()
    if not (os.isatty(0) and os.tcgetpgrp(0) == os.getpgrp()):
        # a group of its own and its builds' (a terminal's job is one already, which Ctrl-C reaches whole), so
        # stopping it stops them and not what started it
        os.setpgrp()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, _stop)
    region = {k: int(v) for k, v in _pairs(args.region)}
    only = {k: json.loads(v) for k, v in _pairs(args.only)}
    variants = [v for v in args.variant.split(',') if v]
    calibrate(variants, args.target, region, only, args.workdir, args.jobs, args.threads, args.gate, args.rounds)


def _stop(number, _frame) -> None:
    signal.signal(number, signal.SIG_DFL)
    os.killpg(0, number)


def _pairs(text: str) -> List[Tuple[str, str]]:
    return [tuple(item.split('=')) for item in text.split(',') if item]


def calibrate(
    variant_ids: Sequence[str],
    target: str,
    region: Dict[str, int],
    only: Dict[str, Any],
    workdir: Path,
    jobs: int,
    threads: int,
    gate: float,
    rounds: int,
) -> Path:
    device, _ = resolve_device(target, {})
    compiler = _compiler(device.generation)
    work = workdir / device.part / compiler
    evidence = Evidence(work / 'evidence.json')
    plans = []
    for variant_id in variant_ids:
        variant = _variant(variant_id)
        descriptor = DESCRIPTORS[variant.op_type]
        own = {name: least for name, least in region.items() if name in descriptor.features}
        plans.append(Plan(descriptor.space, variant, device.part, compiler, own, work / 'designs', jobs))
    _known('--region', region, {name for p in plans for name in DESCRIPTORS[p.variant.op_type].features})
    _known('--only', only, {name for p in plans for name in p.space.choices})
    saved = work / 'transport.json'
    vehicle = next((plan for plan in plans if plan.variant.variant_id == transport.VEHICLE), None)
    fit = json.loads(saved.read_text()) if saved.exists() else None  # an earlier run's on this target
    if vehicle is None and fit is None:
        raise RuntimeError(
            f"{transport.VEHICLE} fits the target's transport, but neither it nor an earlier run calibrated it here: "
            'calibrate it too.'
        )
    for plan in plans:
        plan.survey({name: value for name, value in only.items() if name in plan.space.choices})
        print(f'{plan.variant.variant_id}: {len(plan.choices)} code groups', flush=True)
    checked = _preflight(plans, evidence, jobs, threads, device.generation)

    fitted = work / 'fitted'
    fitted.mkdir(parents=True, exist_ok=True)
    path = None
    for done, plan in enumerate(plans, start=1):  # the artifact after every variant: a stopped run keeps them
        _calibrate_variant(plan, evidence, threads, gate, rounds, checked, fitted)
        if plan is vehicle:
            link_latency, setups = _fit_transport(plan, evidence, threads, fitted, checked)
            fit = {'link_latency': link_latency, 'transport': setups}
            saved.write_text(json.dumps(fit))
        if fit is not None:
            path = _save_artifact(fitted, fit, variant_ids[:done])
    return path


def _save_artifact(fitted: Path, fit: Dict[str, Any], calibrated: Sequence[str]) -> Path:
    """The generation's artifact (`ARTIFACTS`) from every variant fitted on the target, and `fit`'s transport."""
    proxy = _artifact(fitted, fit['link_latency'], fit['transport'])
    for variant_id in sorted(set(calibrated) - set(proxy.params)):
        print(f'{variant_id}: no cost model, too few kernels a held-out one could check', flush=True)
    path = ARTIFACTS / f'{proxy.generation.lower()}.json'
    proxy.save(path)
    print(
        f"{path}: {sorted(proxy.params)}, link latency {fit['link_latency']}, transport {fit['transport']}", flush=True
    )
    return path


def _known(option: str, given: Dict[str, Any], names: set) -> None:
    unknown = sorted(set(given) - names)
    if unknown:
        raise ValueError(f'{option} names {unknown}, which none of the variants calibrated here has.')


def _calibrate_variant(
    plan: 'Plan', evidence: 'Evidence', threads: int, gate: float, rounds: int, checked, fitted: Path
) -> None:
    """Sample, build and gate one variant's code groups; write what its fit is made of to `fitted`."""
    variant_id = plan.variant.variant_id
    for length in plan.space.lengths:
        for group in plan.choices:
            plan.extend(group, length, FIT, VALIDATE, least=True)
    previous = fitted / f'{variant_id}.json'
    held_out = (
        {r['design'] for r in json.loads(previous.read_text())['records'] if r['use'] == 'validate'}
        if previous.exists()
        else set()
    )
    plan.adopt(evidence, held_out)
    probe, missed = {}, set()
    for round_ in range(rounds):
        plan.drop(_build(plan, plan.designs(), evidence, threads, False, checked))
        plan.drop(_build(plan, plan.stall_designs(evidence), evidence, threads, True, checked))
        records = plan.records(evidence)
        sample, probe, missed, proxy = _gate(records, plan, gate)
        print(
            f'{variant_id} round {round_ + 1}: {len(records)} kernels, '
            f'{sum(len(m["classes"]) for m in proxy.models.values())} loop classes fitted; to sample: '
            f'{sum(map(len, sample.values()))}, to probe: {sum(map(len, probe.values()))}, '
            f'over the {gate:.0%} gate: {len(missed)}',
            flush=True,
        )
        fit = fitted / f'{variant_id}.partial'  # every round's: a run stopped later keeps it
        fit.write_text(json.dumps({'region': plan.region, 'records': records, 'excluded': sorted(missed)}))
        os.replace(fit, fitted / f'{variant_id}.json')
        if not (sample or probe) or round_ == rounds - 1:
            break
        # each pick is the point farthest from those taken before it: the same order every run picks the same
        for (group, length), wanted in sample.items():
            if None in wanted:  # no fit of any class yet: points far apart
                plan.extend(group, length, GROW, VALIDATE // 2, least=False)
            for role, loop in sorted(wanted - {None}):
                plan.extend(group, length, 2, 1, least=False, within=_in_class(proxy, role, loop))
        for (group, length), classes in probe.items():
            for role, loop in classes:
                plan.extend(group, length, 0, 1, least=False, within=_in_class(proxy, role, loop))
    for key in sorted(missed):  # never estimated by the cost model: the analytic estimate times them
        print(f'  over the gate after {rounds} rounds, left out: {key}', flush=True)
    if probe:  # their nearest calibrated kernels' schedules estimate them, unchecked
        print(f'  not accepted after {rounds} rounds: the unmeasured classes of {len(probe)} groups', flush=True)


def _preflight(plans: List['Plan'], evidence: 'Evidence', jobs: int, threads: int, generation: str) -> FrozenSet:
    """Before any long build: the largest kernel of each variant compiled (`Plan.largest_design`), and the run stopped
    where even it does not read as a loop plan (`listing.loop_plan`) -- a call, a branch on data --
    which no number of builds would change. Returns the listing forms calibration reads kernels by: those checked
    against the simulator (`listing.CHECKED`), with the installed compiler's where it is new and those kernels,
    simulated, count every instruction the simulator profiles (`_measure` refuses a miscount)."""
    largest = {p.variant.variant_id: p.largest_design() for p in plans}
    empty = sorted(v for v, design in largest.items() if design is None)
    if empty:
        raise RuntimeError(f'{empty}: lowering accepts no single-kernel design of their calibration space.')
    jobs_ = [
        (p.model(largest[p.variant.variant_id]), p.variant.variant_id, p.part, threads, p.out.parent / 'preflight')
        for p in plans
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        listings = list(pool.map(_least_listing, jobs_))
    forms = {(generation, compiler_version(listing)) for listing in listings}
    if len(forms) != 1:
        raise RuntimeError(f'the installed compiler writes listings in {len(forms)} forms: {sorted(forms)}.')
    (form,) = forms
    checked = CHECKED | {form}
    unread = {}
    for plan, listing in zip(plans, listings):
        try:
            if loop_plan(listing, generation, checked).conditional:
                unread[plan.variant.variant_id] = 'its run branches on data'
        except ScheduleUnavailable as reason:
            unread[plan.variant.variant_id] = str(reason)
    if unread:
        raise RuntimeError(
            'the listing reader cannot count the kernels of: '
            + '; '.join(f'{variant} ({reason})' for variant, reason in sorted(unread.items()))
            + '. Calibrate the others.'
        )
    if form in CHECKED:
        return CHECKED
    print(f'listings of {form[1]} not checked yet: checking them against the simulator', flush=True)
    counted = 0
    for p in plans:
        designs = [dict(largest[p.variant.variant_id], simulate=True)]
        failed = _build(p, designs, evidence, threads, True, checked)
        if failed:
            raise RuntimeError(f'{p.variant.variant_id}: its least kernel failed to build: {sorted(failed)}.')
        counted += sum(evidence.measured(k)['cycles'] is not None for d in designs for k in d['kernels'])
    if not counted:
        raise RuntimeError(f'no simulated kernel could check the listings of {form[1]}: none read as a loop plan.')
    print(f'listings of {form[1]}: all {counted} simulated kernels counted as profiled', flush=True)
    return checked


def _least_listing(job) -> Path:
    """One design compiled: the listing of its first kernel of the variant."""
    (model, directives, _), variant_id, part, threads, out = job
    name = f'least_{model.graph.name}_{digest(directives)}'
    shutil.rmtree(out / name, ignore_errors=True)
    m = _lowered(model, directives, part, name, out, written=True)
    with _limited(name):
        m.build('compile', jobs=threads, log_to_stdout=False)
    report = json.loads((out / name / 'Work' / 'reports' / 'compiler_report.json').read_text())
    ours = {sanitize_identifier(i.name) for i in m.context.ir.execution if i.variant.variant_id == variant_id}
    tile = next((kernel.tile for kernel in compiled_kernels(report, ROLES) if kernel.graph in ours), None)
    if tile is None:
        raise RuntimeError(f'{name}: compiled, but no kernel of {variant_id} to read.')
    return out / name / 'Work' / 'aie' / tile / 'Release' / f'{tile}.lst'


class Evidence:
    """Compiled and simulated kernels by measurement key (`KernelSpecialization.key`): what compiling and simulating
    showed, nothing derived from lowering, and what each kernel was compiled from. Kept across runs; saved after every
    design. A measurement stands while its kernel is compiled from the same (`measured`); its simulated cycles, while
    it compiles to the same schedule (`add`)."""

    def __init__(self, path: Path):
        self.path = path
        self.kernels: Dict[str, Dict] = json.loads(path.read_text()) if path.exists() else {}

    def measured(self, kernel: Dict) -> Optional[Dict]:
        """The measurement of a surveyed kernel where it stands: the source the compiler built it from, with its
        headers, options and parameter template, unchanged (`compiled_from`); for a build Vitis refused, none of its
        kernel's sources changed."""
        found = self.kernels.get(kernel['key'])
        if found is None:
            return None
        fingerprints = source_fingerprints(kernel['kernel'], kernel['template'])
        if 'refusal' in found:
            return found if found['fingerprints'] == fingerprints else None
        return found if fingerprints.get(found['source']) == found['fingerprint'] else None

    def has(self, kernels: List[Dict], simulated: bool) -> bool:
        found = [self.measured(kernel) for kernel in kernels]
        return all(f is not None and (not simulated or f['cycles'] is not None or 'refusal' in f) for f in found)

    def refused(self, design: Dict) -> bool:
        return any('refusal' in (self.measured(kernel) or {}) for kernel in design['kernels'])

    def carries(self, kernels: List[Dict]) -> bool:
        """Whether a compile-only rebuild may carry some kernel's simulated cycles over (`add`): measured before
        what it is compiled from changed."""
        return any(
            self.measured(kernel) is None and self.kernels.get(kernel['key'], {}).get('cycles') is not None
            for kernel in kernels
        )

    def add(self, found: Dict[str, Dict]) -> None:
        for key, kernel in found.items():
            known = self.kernels.get(key, {})
            if known.get('cycles') is not None and kernel['cycles'] is None:
                if _same_build(known, kernel):
                    continue  # never forget a measurement for a compile-only rebuild of the same kernel
                if _same_schedule(known, kernel):  # changed sources, compiled to the same: the same cycles
                    kernel = {**kernel, 'cycles': known['cycles']}
            self.kernels[key] = kernel
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix('.partial')
        part.write_text(json.dumps(self.kernels))
        os.replace(part, self.path)


def _same_build(one: Dict, other: Dict) -> bool:
    """Whether two measurements are of a kernel compiled from the same."""
    return all(one.get(name) == other.get(name) for name in ('source', 'fingerprint'))


def _same_schedule(one: Dict, other: Dict) -> bool:
    """Whether two measurements are of kernels compiled to the same schedule: loops, trips and tagged bundles in
    program order (`listing.Loop.record`), and the bundles around them."""
    if one.get('plan') is None:
        return False
    return all(one.get(name) == other.get(name) for name in ('plan', 'static', 'wrapper'))


class Plan:
    """Per code group and chain length, the designs calibration builds: points sampled far apart among the
    legal lattice points, each kept as what lowering showed of it and rebuilt when compiled."""

    def __init__(self, space, variant, part: str, compiler: str, region: Dict[str, int], out: Path, jobs: int):
        self.space, self.variant, self.part, self.compiler = space, variant, part, compiler
        self.region, self.out, self.jobs = region, out, jobs
        self.lattice = [dict(zip(space.shape, values)) for values in itertools.product(*space.shape.values())]
        self.spans = {a: (math.log2(min(v)), math.log2(max(v))) for a, v in space.shape.items()}
        self.choices: Dict[str, Dict[str, Any]] = {}  # group -> the choices that reach it
        self.picked: Dict[Tuple[str, int], Dict[str, List[Dict]]] = {}  # (group, length) -> use -> designs
        self.surveyed: Dict[Tuple[str, int], List[Dict]] = {}  # (group, length) -> its legal designs (`survey`)
        self.failed: set = set()  # designs that failed to build, never picked again

    def survey(self, only: Dict[str, Any]) -> None:
        """Lower every choice making `only`'s at every lattice point and chain length, and keep, per code group and
        length, one legal design per kernel coordinate: a group a shape selects, as row blocks a tiling widens to,
        is found wherever the lattice reaches it."""
        choices = [dict(zip(self.space.choices, values)) for values in itertools.product(*self.space.choices.values())]
        jobs = [
            self._job(choice, point, length)
            for choice in choices
            if all(choice[name] == value for name, value in only.items())
            for length in self.space.lengths
            for point in self.lattice
        ]
        with ProcessPoolExecutor(max_workers=self.jobs) as pool:
            designs = list(pool.map(_survey, jobs))  # one at a time: a lattice's costliest points lie together
        seen = set()
        for job, design in zip(jobs, designs):
            if design is None:
                continue
            coordinate = (design['length'], tuple(k['coordinate'] for k in design['kernels']))
            if coordinate in seen:
                continue
            seen.add(coordinate)
            self.choices.setdefault(design['group'], design['choice'])
            self.surveyed.setdefault((design['group'], design['length']), []).append(design)
        # the region names its op type's features: of them, those the variant's kernels hold
        held = {name for designs in self.surveyed.values() for d in designs for name in d['features']}
        self.region = {name: least for name, least in self.region.items() if name in held}

    def largest_design(self) -> Optional[Dict]:
        """The single-kernel design of most work among every legal one, which preflight reads first (`_preflight`)."""
        single = [d for (_, length), designs in self.surveyed.items() if length == 1 for d in designs]
        return max(single, key=lambda d: (math.prod(d['features'].values()), d['name'])) if single else None

    def extend(self, group: str, length: int, fit: int, validate: int, least: bool, within=None) -> None:
        """Pick `fit` more fitting points and `validate` more validation points inside the region for a group and
        chain length -- of the designs `within` takes, where given -- each farthest from those it has; and, first,
        the lattice's least legal point."""
        legal = self.surveyed.get((group, length), [])
        picked = self.picked.setdefault((group, length), {'fit': [], 'validate': [], 'least': []})
        if least and legal:
            picked['least'].append(min(legal, key=lambda d: (sum(d['point'].values()), tuple(d['point'].values()))))
        inside = [d for d in legal if _inside(d, self.region) and (within is None or within(d))]
        for kind, count in (('fit', fit), ('validate', validate)):
            for _ in range(count):
                taken = [d for designs in picked.values() for d in designs]
                names = {d['name'] for d in taken} | self.failed
                candidates = [d for d in inside if d['name'] not in names]
                if not candidates:
                    return
                picked[kind].append(self._farthest(taken, candidates))

    def adopt(self, evidence: 'Evidence', held_out: Collection[str] = ()) -> None:
        """Take also every legal design inside the region the evidence measured and none picked, compiled by an
        earlier run at no build now: to fit on, but for those that run held out (`held_out`), held out again."""
        for (group, length), legal in self.surveyed.items():
            picked = self.picked.setdefault((group, length), {'fit': [], 'validate': [], 'least': []})
            taken = {d['name'] for designs in picked.values() for d in designs} | self.failed
            for d in legal:
                if (
                    d['name'] not in taken
                    and _inside(d, self.region)
                    and evidence.has(d['kernels'], False)
                    and not evidence.refused(d)
                ):
                    picked['validate' if d['name'] in held_out else 'fit'].append(d)

    def model(self, design: Dict):
        """A design's ONNX model, directives and simulation inputs."""
        if 'model' in design:
            return design['model'], design['directives'], design['feeds']
        return self.space.build(design['name'], {**design['choice'], **design['point']}, design['length'], self.variant)

    def drop(self, names: set) -> None:
        """Forget designs that failed to build, and pick them no more."""
        self.failed |= names
        for picked in self.picked.values():
            for use, designs in picked.items():
                picked[use] = [d for d in designs if d['name'] not in names]

    def designs(self) -> List[Dict]:
        return [d for picked in self.picked.values() for designs in picked.values() for d in designs]

    def stall_designs(self, evidence: 'Evidence') -> List[Dict]:
        """Per group, the single kernels of least and most work it fits on, of those compiled that the listing
        reader counts."""
        out = []
        for (group, length), picked in self.picked.items():
            counted = [
                d
                for d in picked['fit']
                if all((evidence.measured(k) or {}).get('static') is not None for k in d['kernels'])
            ]
            if length == 1 and counted:
                work = sorted(counted, key=lambda d: math.prod(d['features'].values()))
                out += [dict(work[0], simulate=True), dict(work[-1], simulate=True)]
        return out

    def records(self, evidence: Evidence) -> List[Dict]:
        """Every picked kernel's record: what lowering derives, with what compiling and simulating showed."""
        records = []
        for picked in self.picked.values():
            for kind, designs in picked.items():
                for design in designs:
                    space = {name: design[name] for name in ('choice', 'point', 'length')}
                    for kernel in design['kernels']:
                        found = evidence.measured(kernel)
                        if found is not None:
                            records.append(
                                {**kernel, **found, 'design': design['name'], 'use': kind, 'compiler': self.compiler,
                                 'space': space}
                            )  # fmt: skip
        return records

    def _job(self, choice: Dict[str, Any], point: Dict[str, int], length: int) -> Tuple:
        return (self.variant.variant_id, self.part, self.compiler, choice, point, length, self.out)

    def _farthest(self, taken: List[Dict], candidates: List[Dict]) -> Dict:
        """The candidate farthest from the taken points in the log-scaled lattice; the least one when none is taken;
        ties to the least."""
        order = sorted(candidates, key=lambda d: tuple(d['point'].values()))
        if not taken:
            return order[0]
        at = np.array([self._position(d['point']) for d in order])
        to = np.array([self._position(d['point']) for d in taken])
        distance = np.linalg.norm(at[:, None, :] - to[None, :, :], axis=2).min(axis=1)
        return order[int(np.argmax(distance))]

    def _position(self, point: Dict[str, int]) -> List[float]:
        return [(math.log2(point[a]) - lo) / ((hi - lo) or 1) for a, (lo, hi) in self.spans.items()]


def _survey(job: Tuple) -> Optional[Dict]:
    """One choice, shape point and chain length of a variant, lowered: what its kernels are -- not those of the ops
    feeding it -- or None if lowering refuses it or it selects another variant."""
    variant_id, part, compiler, choice, point, length, out = job
    warnings.filterwarnings('ignore')
    variant = _variant(variant_id)
    name = f'{variant.op_type}_{digest([variant_id, choice, point, length])}'
    try:  # the model builder refuses a point it has no valid model of; lowering, one it cannot build
        model, directives, _ = DESCRIPTORS[variant.op_type].space.build(name, {**choice, **point}, length, variant)
        m = _lowered(model, directives, part, name, out, tiles=_directed_tiles(directives))
    except UNBUILT:
        return None
    kernels = []
    for inst in m.context.ir.execution:
        if inst.variant.op_type != variant.op_type:
            continue
        spec = kernel_specialization(inst)
        if spec.variant_id != variant_id:
            return None
        kernels += [
            {
                'instance': sanitize_identifier(inst.name),
                'variant': spec.variant_id,
                'role': role,
                'key': spec.key(role, part, compiler),
                'group': spec.group,
                'coordinate': spec.coordinate,
                'features': spec.features,
                'trips': list(spec.trips),
                'kernel': spec.kernel,
                'template': spec.template,
            }
            for role in sorted(set(spec.roles))
        ]
    if not kernels:  # its op left unfused
        return None
    features = kernels[0]['features']
    return {'name': name, 'choice': choice, 'point': point, 'length': length, 'group': kernels[0]['group'],
            'features': features, 'kernels': kernels}  # fmt: skip


@lru_cache(maxsize=None)
def _variant(variant_id: str):
    variant = next(
        (v for op in DESCRIPTORS for v in get_op_impl_registry().candidates(op) if v.variant_id == variant_id), None
    )
    if variant is None:
        raise ValueError(f'{variant_id}: no registered variant of an op type with a cost descriptor.')
    return variant


def _gate(records: List[Dict], plan: 'Plan', gate: float):
    """A fit on the non-validation kernels, and what it lacks: per group and chain length, the loop classes (role,
    class) to sample -- a class whose validation kernel the fit misses by more than `gate` or cannot estimate -- or
    None where a role has no fit yet; the unmeasured classes to probe, in order; the classes (`class_key`) a
    validation kernel finds over the gate. Every class lowering reaches inside the region and none calibrated takes
    one validation kernel, which tests the fit where it carries over (its nearest calibrated kernel's schedule): a
    small trip can change what the compiler unrolls, which no neighbour's schedule shows. A kernel the listing reader
    cannot count (a call or a branch on data in run) is no evidence either way, and a class of none but such kernels
    is probed no more."""
    fit = _stalled([r for r in records if r['use'] != 'validate'])
    proxy = KernelProxy.calibrate(fit, {plan.variant.variant_id: plan.region}, 0, dict.fromkeys(SETUPS, 0.0))
    by_key, by_group = {r['key']: r for r in records}, defaultdict(list)
    for r in records:
        by_group[r['group']].append(r)
    sample: Dict[Tuple[str, int], set] = defaultdict(set)
    probe: Dict[Tuple[str, int], List[Tuple[str, str]]] = {}
    missed = set()
    for (group, length), picked in plan.picked.items():
        taken = {d['name'] for ds in picked.values() for d in ds}
        counted, uncounted = defaultdict(int), defaultdict(int)
        for r in by_group[group]:
            if r['design'] in taken and _inside(r, plan.region):
                where = _where(proxy, r)
                if where is not None:
                    (counted if r['static'] is not None else uncounted)[where] += 1
        unprobed = set()  # classes a design not yet picked holds that none measured
        for design in plan.surveyed.get((group, length), []):
            if design['name'] in taken or design['name'] in plan.failed or not _inside(design, plan.region):
                continue
            for kernel in design['kernels']:
                where = _where(proxy, {**kernel, 'group': group})
                if where is None:
                    continue
                if where[1] in proxy.models[_model_key(kernel['variant'], kernel['role'], group)]['classes']:
                    continue
                if not counted[where] and uncounted[where] < 2:  # two compiled, neither read as a count: no more
                    unprobed.add(where)
        for design in picked['validate']:
            for kernel in design['kernels']:
                record = by_key.get(kernel['key'])
                if record is None or record['static'] is None:
                    continue
                where = _where(proxy, record)
                held = static(proxy.models, record)
                if held is None:
                    sample[group, length].add(where)
                    continue
                key = _model_key(record['variant'], record['role'], group)
                if abs(held / record['static'] - 1) > gate:
                    sample[group, length].add(where)
                    missed.add(class_key(key, where[1]))
        if unprobed:
            probe[group, length] = sorted(unprobed)
    return {key: wanted for key, wanted in sample.items() if wanted}, probe, missed, proxy


def _inside(design: Mapping, region: Mapping[str, int]) -> bool:
    """Whether a design's features are all at least the region's least."""
    return all(design['features'][n] >= least for n, least in region.items())


def _stalled(records: List[Dict]) -> List[Dict]:
    """The records of the groups a simulated single kernel measured the stalls of (`KernelProxy.stalls`), with the
    groups left out named: a group none of whose single kernels the listing reader counts has no estimate."""
    measured = {(r['variant'], r['group']) for r in records if r['role'] == 'single' and r.get('cycles') is not None}
    unmeasured = {(r['variant'], r['group']) for r in records if r['static'] is not None} - measured
    for variant, group in sorted(unmeasured):
        print(f'  no single kernel of it simulated, left out: {variant} {group}', flush=True)
    return [r for r in records if (r['variant'], r['group']) in measured]


def _where(proxy: KernelProxy, record: Mapping) -> Optional[Tuple[str, str]]:
    """A kernel's (role, loop class) under the proxy's thresholds for its group and role; None where it has none."""
    model = proxy.models.get(_model_key(record['variant'], record['role'], record['group']))
    return None if model is None else (record['role'], loop_class(record['trips'], model['thresholds']))


def _in_class(proxy: KernelProxy, role: str, loop: str):
    """Whether a design has a kernel of the role in the loop class."""
    return lambda design: any(_where(proxy, k) == (role, loop) for k in design['kernels'] if k['role'] == role)


def _fit_transport(plan: Plan, evidence: Evidence, threads: int, fitted: Path, checked: FrozenSet):
    """Fit, each through `estimate`, the boundary setup on simulated single kernels, then the cascade link latency on
    simulated chains, then the lock and DMA setups on the handoff models."""
    # the kernels' fit, once: the fit below varies only the proxy's link latency and setups
    so_far = _artifact(fitted, 0, dict.fromkeys(SETUPS, 0.0))
    models = {}

    def covered(name, model, directives) -> Optional[str]:
        """None where lowering builds the model and the cost model estimates all of it, else why not."""
        try:
            models[name] = _lowered(model, directives, plan.part, name, plan.out)
        except UNBUILT as error:
            return f'lowering does not build it: {str(error).splitlines()[0]}'
        return _uncovered(estimate(models[name], so_far))

    # per chain length's group, its first fitted chain the cost model estimates; the single kernels simulated alone
    chains = {}
    for (group, length), picked in plan.picked.items():
        for d in picked['fit']:
            if length > 1 and (group, length) not in chains and covered(d['name'], *plan.model(d)[:2]) is None:
                chains[group, length] = dict(d, simulate=True)
    chains = list(chains.values())
    singles = [d for d in plan.stall_designs(evidence) if covered(d['name'], *plan.model(d)[:2]) is None]
    # the first calibrated choice with two handoff models the cost model estimates
    handoffs, refused = [], {}
    choices = {json.dumps(choice, sort_keys=True): choice for choice in plan.choices.values()}
    device, _ = resolve_device(plan.part, {})
    for choice in choices.values():
        usable = []
        for name, (model, directives, feeds) in transport.models(plan.variant, choice, device).items():
            refused[name] = covered(name, model, directives)
            if refused[name] is None:
                usable.append({'name': name, 'model': model, 'directives': directives, 'feeds': feeds, 'kernels': []})
        handoffs = max(handoffs, usable, key=len)
        if len(handoffs) >= 2:
            break
    if len(handoffs) < 2 or not chains or not singles:
        reasons = '; '.join(f'{name}: {why}' for name, why in refused.items() if why)
        raise RuntimeError(
            f'{plan.variant.op_type}: {len(handoffs)} handoff models, {len(chains)} chains and {len(singles)} single '
            f'kernels the cost model estimates: too few to fit transport. {reasons}'
        )
    failed = _build(plan, chains + singles + handoffs, evidence, threads, True, checked, projects=True)
    if failed:  # each is a design lowering builds of kernels compiled before: a failure is no point to fit around
        raise RuntimeError(f'transport designs failed to build: {sorted(failed)}')
    measured = {d['name']: _measured(plan.out / d['name']) for d in chains + singles + handoffs}
    unmeasured = sorted(name for name, found in measured.items() if found is None)
    if unmeasured:
        raise RuntimeError(f'simulated but no latency or interval to read, even rebuilt: {unmeasured}')

    def estimated(name, link_latency, setups):
        e = estimate(models[name], dataclasses.replace(so_far, link_latency=int(link_latency), transport=dict(setups)))
        if _uncovered(e) is not None:
            raise RuntimeError(f'{name}: the calibrated cost model does not cover it: {_uncovered(e)}')
        return e

    def error(designs, quantities, link_latency, setups) -> float:
        """The median relative error of each quantity over the designs, summed."""
        found = [estimated(d['name'], link_latency, setups) for d in designs]
        return sum(
            float(np.median([abs(getattr(e, q)[1] / measured[d['name']][q] - 1) for d, e in zip(designs, found)]))
            for q in quantities
        )

    # a single kernel times no cascade: what its measured latency adds to the estimate is its boundary crossings'
    residuals = [measured[d['name']]['latency'] - estimated(d['name'], 0, so_far.transport).latency[1] for d in singles]
    setups = {**so_far.transport, 'boundary': float(np.median(residuals))}
    # from no stall to below the words in flight: a later read would hold a cascade under a word a cycle
    depth = models[chains[0]['name']].context.device.cascade_words_in_flight
    link_latency = min(range(depth), key=lambda latency: error(chains, ('latency', 'interval'), latency, setups))
    lock, dma = min(
        itertools.product(range(0, 201, 10), range(0, 401, 10)),
        key=lambda s: error(handoffs, ('latency',), link_latency, {**setups, 'lock': s[0], 'dma': s[1]}),
    )
    return link_latency, {**setups, 'lock': float(lock), 'dma': float(dma)}


def _uncovered(e) -> Optional[str]:
    """Why an estimate is not the cost model's alone -- kernels the analytic estimate times -- or None."""
    reasons = [f'{", ".join(names)}: {reason}' for reason, names in e.uncalibrated.items()]
    return reasons[0] if reasons else None


def _artifact(fitted: Path, link_latency: int, setups: Dict[str, float]) -> KernelProxy:
    """The cost model of every variant calibrated for the part, each on the records its last run fitted."""
    runs = {path.stem: json.loads(path.read_text()) for path in sorted(fitted.glob('*.json'))}
    records = _stalled([r for run in runs.values() for r in run['records']])
    regions = {v: run['region'] for v, run in runs.items()}
    excluded = {key for run in runs.values() for key in run['excluded']}
    return KernelProxy.calibrate(records, regions, link_latency, setups, excluded)


_REFUSED = {'part': None, 'generation': None, 'plan': None, 'static': None, 'wrapper': None, 'cycles': None}


def _build(
    plan: Plan,
    designs: List[Dict],
    evidence: Evidence,
    threads: int,
    simulate: bool,
    checked: FrozenSet,
    projects: bool = False,
) -> set:
    """Build each design whose kernels the evidence lacks -- compile-only, or simulated -- and add what it showed;
    with `projects`, also each simulated design whose project holds no simulation of it as it lowers now (`_current`):
    a transport benchmark lists no kernels, and a measured latency stands on more than they were compiled from.
    Compile-only designs, and simulated ones whose kernels may carry their cycles over (`Evidence.carries`), are built
    `BATCH` to a compile first, and alone where a batch did not give what they need: one of them failed, or they
    lowered otherwise together. Returns the designs that failed, ever."""
    todo, gone = {}, set()
    out = evidence.path.parent / 'designs'
    for design in designs:
        simulated = simulate or design.get('simulate', False)
        known = evidence.has(design['kernels'], simulated)
        if projects and not evidence.refused(design) and not _current(plan, design, out):
            gone.add(design['name'])
        if known and design['name'] not in gone:
            continue
        todo[design['name']] = (design, simulated)
    compiled = [d for d, simulated in todo.values() if not simulated or evidence.carries(d['kernels'])]
    batches = [compiled[i : i + BATCH] for i in range(0, len(compiled), BATCH)] if len(compiled) > 1 else []
    with ProcessPoolExecutor(max_workers=plan.jobs) as pool:
        futures = {pool.submit(_measure, _batch(plan, batch, threads, checked), out): batch for batch in batches}
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                found = future.result()
            except (BuildFailed, *UNBUILT):  # each of them is built alone below
                found = {}
            evidence.add(found)
            print(f'  [batch {done}/{len(futures)}] {len(futures[future])} designs: {len(found)} kernels', flush=True)
    alone = [(d, s) for d, s in todo.values() if d['name'] in gone or not evidence.has(d['kernels'], s)]
    failed = set()
    with ProcessPoolExecutor(max_workers=plan.jobs) as pool:
        futures = {
            pool.submit(_measure, (d['name'], *plan.model(d), s, threads, plan.part, checked), out): d for d, s in alone
        }
        for done, future in enumerate(as_completed(futures), start=1):
            design = futures[future]
            try:
                found = future.result()
            except BuildFailed as error:  # a design Vitis fails to build is evidence too: never built again
                found = {
                    k['key']: {
                        **_REFUSED,
                        'refusal': str(error)[-500:],
                        'fingerprints': source_fingerprints(k['kernel'], k['template']),
                    }
                    for k in design['kernels']
                    if evidence.measured(k) is None  # one compiled before keeps its record: its design failed, not it
                }
                failed.add(design['name'])
            except UNBUILT:  # lowering, placing it, refuses what it surveyed: no evidence of its kernels
                found = {}
                failed.add(design['name'])
            evidence.add(found)
            outcome = 'failed' if design['name'] in failed else f'{len(found)} kernels'
            print(f"  [{done}/{len(futures)}] {design['name']}: {outcome}", flush=True)
    return failed | {d['name'] for d in designs if d['kernels'] and evidence.refused(d)}


def _batch(plan: Plan, designs: List[Dict], threads: int, checked: FrozenSet) -> Tuple:
    """A compile-only job of the designs side by side in one model: each its own inputs, layers and output, its
    names prefixed by its place in the batch."""
    from onnx import compose, helper

    parts = [plan.model(d) for d in designs]
    graphs = [compose.add_prefix(model, f'd{i}_').graph for i, (model, _, _) in enumerate(parts)]
    name = f"batch_{digest(sorted(d['name'] for d in designs))}"
    graph = helper.make_graph(
        [node for g in graphs for node in g.node],
        name,
        [value for g in graphs for value in g.input],
        [value for g in graphs for value in g.output],
        [tensor for g in graphs for tensor in g.initializer],
    )
    model = helper.make_model(graph, opset_imports=parts[0][0].opset_import, ir_version=parts[0][0].ir_version)
    directives = {f'd{i}_{layer}': value for i, (_, layers, _) in enumerate(parts) for layer, value in layers.items()}
    return name, model, directives, {}, False, threads, plan.part, checked


def _measure(job, out: Path) -> Dict[str, Dict]:
    """Build one design -- compiled, and simulated if asked -- and read each kernel's schedule and cycles. Only a
    simulated project is kept, read again; a failed build's error is all the evidence it gives."""
    name, simulate = job[0], job[4]
    try:
        found = _kernels(job, out)
    except BaseException:
        shutil.rmtree(out / name, ignore_errors=True)
        raise
    if not simulate:
        shutil.rmtree(out / name)
    return found


def _kernels(job, out: Path) -> Dict[str, Dict]:
    """Each kernel's schedule and cycles, its design built in out/<name>."""
    name, model, directives, feeds, simulate, threads, part, checked = job
    warnings.filterwarnings('ignore')
    shutil.rmtree(out / name, ignore_errors=True)
    m = _lowered(model, directives, part, name, out, written=True)
    if simulate:
        (out / name / _WRITTEN).write_text(_written(out / name))
    with _limited(name):
        m.build('all' if simulate else 'compile', jobs=threads, log_to_stdout=False)
    if simulate:
        with _quiet():
            m.predict(feeds, simulator='aie', quantize_in=False, dequantize_out=False, aie_profile=True)
    device = m.context.device
    compiler = _compiler(device.generation)
    project = out / name
    report = json.loads((project / 'Work' / 'reports' / 'compiler_report.json').read_text())
    instances = {sanitize_identifier(inst.name): inst for inst in m.context.ir.execution}
    found = {}
    for kernel in compiled_kernels(report, ROLES):
        spec = kernel_specialization(instances[kernel.graph])
        role = kernel.role
        if role is None:  # a kernel no cascade specialises: the one tile of its graph
            if spec.roles != ('single',):
                raise RuntimeError(f'{name} {kernel.tile}: names no cascade role, but its graph chains {spec.roles}.')
            role = 'single'
        listing = project / 'Work' / 'aie' / kernel.tile / 'Release' / f'{kernel.tile}.lst'
        try:
            plan = loop_plan(listing, device.generation, checked)
            static = None if plan.conditional else plan.cycles()
            # a run the compiler inlined is counted with its wrapper's bundles: none apart
            wrapper = 0 if plan.inlined else wrapper_bundles(listing, device.generation, checked)
        except ScheduleUnavailable:
            plan, static, wrapper = None, None, None
        cycles = None
        if simulate and static is not None:
            profile = run_profile(project, kernel.tile, plan.inlined, plan.callees)
            if profile['instructions'] != static * profile['calls']:
                raise RuntimeError(f'{name} {kernel.tile}: profiled instructions do not match its loop plan.')
            cycles = profile['cycles'] / profile['calls']
        found[spec.key(role, device.part, compiler)] = {
            'source': kernel.source,
            'fingerprint': compiled_from(spec.kernel, kernel.source, spec.template),
            'part': device.part,
            'generation': device.generation,
            'plan': None if plan is None else plan.record(),
            'static': static,
            'wrapper': wrapper,
            'cycles': cycles,
        }
    return found


@contextlib.contextmanager
def _limited(name: str):
    """A build in a pool worker, stopped past `BUILD_LIMIT` (`_stop_builds`) and raised as failed."""
    stopped = threading.Event()

    def stop():
        stopped.set()
        _stop_builds()

    timer = threading.Timer(BUILD_LIMIT, stop)
    timer.start()
    try:
        yield
    except BuildFailed as error:
        if stopped.is_set():
            raise BuildFailed(f'{name}: stopped after building {BUILD_LIMIT} s') from error
        raise
    finally:
        timer.cancel()


def _stop_builds() -> None:
    """Kill every process below this one, a pool worker: its build's. The compiler starts a session of its own, out of
    any process group's reach, so each is stopped first, until none is left to fork or be orphaned."""
    stopped = set()
    while found := _descendants(os.getpid()) - stopped:
        for pid in found:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGSTOP)
        stopped |= found
    for pid in stopped:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _descendants(root: int) -> set:
    """The live processes below `root`."""
    children = defaultdict(list)
    for stat in Path('/proc').glob('[0-9]*/stat'):
        with contextlib.suppress(OSError):
            state, parent = stat.read_text().rsplit(')', 1)[1].split()[:2]
            if state != 'Z':
                children[int(parent)].append(int(stat.parent.name))
    found, todo = set(), [root]
    while todo:
        below = children[todo.pop()]
        found.update(below)
        todo.extend(below)
    return found


_WRITTEN = 'written.sha256'  # a simulated project's `_written`, as it was built


def _written(project: Path) -> str:
    """A digest of the sources aie4ml wrote a project from, which its build and simulation stand on."""
    digest = hashlib.sha256()
    written = [*(project / 'src').rglob('*'), *(project / name for name in ('aie.cfg', 'app.cpp', 'Makefile'))]
    for path in sorted(written):
        if path.is_file():
            digest.update(path.relative_to(project).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _current(plan: 'Plan', design: Dict, out: Path) -> bool:
    """Whether out/<name> holds a simulation (`_measured`) of the design as lowering writes it now."""
    project = out / design['name']
    if _measured(project) is None or not (project / _WRITTEN).exists():
        return False
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        _lowered(*plan.model(design)[:2], plan.part, design['name'], Path(scratch), written=True)
        return _written(Path(scratch) / design['name']) == (project / _WRITTEN).read_text()


def _measured(project: Path) -> Optional[Dict[str, float]]:
    """A simulated project's latency and interval, or None where it holds no simulation that yields both (a run
    stopped or a log cut short)."""
    from ..report import report

    if not (project / 'aiesimulator_output').exists():
        return None
    latency = report(project)['latency']
    cycles, interval = latency.get('latency_cc'), (latency.get('global') or {}).get('avg_cc')
    return None if cycles is None or interval is None else {'latency': float(cycles), 'interval': float(interval)}


def _directed_tiles(directives: Mapping[str, Mapping]) -> Optional[int]:
    """The tiles the layers' parallelism directives give them, or None where one has none: a survey model's design
    is its variant's one op and the ops directed to feed it, so lowering that would split it into other ops is refused
    at once, not searched."""
    pars = [d.get('parallelism') for d in directives.values()]
    return None if not pars or None in pars else sum(int(p['cas_num']) * int(p['cas_length']) for p in pars)


def _lowered(model, directives, part: str, name: str, out: Path, written: bool = False, tiles: Optional[int] = None):
    """The model lowered, its design within `tiles` (AIEConfig MaxTiles) where given, and with `written` its project
    written too, which a build then compiles as is."""
    from ..frontends.onnx import from_onnx

    config = {'Part': part, 'AIEConfig': {'Iterations': ITERATIONS}, 'LayerDirectives': directives}
    if tiles is not None:
        config['AIEConfig']['MaxTiles'] = tiles
    aie_model = from_onnx(model, config, output_dir=out / name, project_name=name)
    with _quiet():
        return aie_model.write() if written else aie_model.run_pipeline()


@contextlib.contextmanager
def _quiet():
    """Standard output discarded, its tools' too: the design search's progress, once per model (thousands here),
    and the simulator's whole log, which its project keeps."""
    sys.stdout.flush()
    saved = os.dup(1)
    with open(os.devnull, 'w') as null:
        os.dup2(null.fileno(), 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


@lru_cache(maxsize=None)
def _compiler(generation: str) -> str:
    compiler = installed_compiler(generation)
    if compiler is None:
        raise RuntimeError('calibration compiles kernels: source the settings of a Vitis that ships its compiler.')
    return compiler


if __name__ == '__main__':
    main()
