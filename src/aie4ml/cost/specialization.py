"""The identity of a compiled kernel, as the compiler builds it. Its `coordinate`, the kernel parameters its op
type's descriptor names (aie4ml.cost.variants), keys a measurement; `group`, those of them that set its code; and
`features`, the others' values. What it is compiled from is the source file the compiler reports building it from,
with every local header that includes, the compiler options and the template its configuration struct is rendered
from (`source_fingerprints`): the struct is that template rendered from the kernel parameters, so the kernels of one
group compiled from one fingerprint differ only in their features and in parameters the descriptor names as not
setting the code."""

from __future__ import annotations

import dataclasses
import enum
import fnmatch
import hashlib
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..aie_types import AIEDataType
from .variants import DESCRIPTORS, NOT_CODE

# Bump when what a measurement records, or how a key is formed, changes.
SCHEMA_VERSION = 4
ROLES = ('single', 'first', 'middle', 'last')  # a kernel's cascade role along its chain

_TEMPLATES = Path(__file__).parent.parent / 'templates'
_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+)"', re.MULTILINE)  # a local header, as a kernel source names it
_IMPORT = re.compile(r"""\{%-?\s*(?:from|import|include)\s+['"]([^'"]+)['"]""")  # a template one renders with


_COMPILER_DIRS = {'AIE': 'target', 'AIE-ML': 'target_aie_ml', 'AIE-MLV2': 'target_aie2ps'}


def installed_compiler(generation: str) -> Optional[str]:
    """The exact AIE compiler the installed Vitis ships for a generation; None without Vitis, or with one laid out
    otherwise."""
    if 'XILINX_VITIS' not in os.environ:
        return None
    release = Path(os.environ['XILINX_VITIS']) / 'aietools' / 'tps' / 'lnx64' / _COMPILER_DIRS[generation]
    release = release / 'chessdir' / 'release_version'
    return release.read_text().split()[1] if release.is_file() else None


def compiled_from(kernel: str, source: str, template: str) -> str:
    """The fingerprint of what a kernel the compiler builds from nnet_utils/`kernel`/`source` is compiled from: that
    source and every local header it includes, the compiler options (aie.cfg; the Makefile adds only include paths
    and graph options), and the parameter template its configuration struct is rendered from
    (firmware/variants/`template`), with every template that one renders with."""
    sources, firmware = _TEMPLATES / 'nnet_utils' / kernel, _TEMPLATES / 'firmware'
    if not (sources / source).is_file():
        raise ValueError(f'{kernel}/{source} is no kernel source under {_TEMPLATES / "nnet_utils"}.')
    files, todo = {firmware / 'aie.cfg.jinja'}, [sources / source]
    while todo:
        path = todo.pop()
        if path in files:
            continue
        files.add(path)
        for name in _INCLUDE.findall(path.read_text()):
            if name == 'parameters.h':  # the configuration struct, rendered from the parameter template
                continue
            found = [at / name for at in (path.parent, _TEMPLATES / 'nnet_utils') if (at / name).is_file()]
            if not found:
                raise ValueError(f'{path.name} includes {name}, which no kernel template provides.')
            todo.append(found[0])
    todo = [firmware / 'variants' / template / 'parameters.h.jinja']
    while todo:
        path = todo.pop()
        if not path.is_file():
            raise ValueError(f'{path.relative_to(_TEMPLATES)}: no such template renders a configuration struct.')
        if path not in files:
            files.add(path)
            todo += [firmware / name for name in _IMPORT.findall(path.read_text())]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(_TEMPLATES).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


@lru_cache(maxsize=None)
def source_fingerprints(kernel: str, template: str) -> Dict[str, str]:
    """Per source in nnet_utils/`kernel`, the fingerprint of the kernels compiled from it against the configuration
    struct `template` renders (`compiled_from`); read once a process, which changes no kernel source."""
    return {
        path.name: compiled_from(kernel, path.name, template)
        for path in sorted((_TEMPLATES / 'nnet_utils' / kernel).glob('*.cpp'))
    }


@dataclass(frozen=True)
class KernelSpecialization:
    """The kernels of one kernel graph as the compiler sees them: chains of `length` kernels compiled from a source
    in nnet_utils/`kernel` against the configuration struct its parameter `template` renders."""

    variant_id: str
    kernel: str
    template: str
    length: int
    coordinate: Optional[str]  # canonical JSON; None when the variant declares no schedule parameters
    group: Optional[str]  # canonical JSON
    features: Optional[Dict[str, int]]
    trips: Optional[Tuple[int, ...]]  # its loops' trip counts (`CostDescriptor.trips`)
    defaults: Dict[str, Any]  # the group's parameters a configuration declares a default for, with it

    @property
    def roles(self) -> Tuple[str, ...]:
        """Each kernel's cascade role along one chain."""
        single, first, middle, last = ROLES
        return (single,) if self.length == 1 else (first, *(middle,) * (self.length - 2), last)

    def key(self, role: str, part: str, compiler: str) -> str:
        """A measurement's key: the kernels of one coordinate and role on one target compile alike, as calibration
        checks; what they are compiled from is the measurement's own record (`compiled_from`)."""
        if self.coordinate is None:
            raise ValueError(f'{self.variant_id} has no cost descriptor: none of its kernels is measured.')
        if role not in self.roles:
            raise ValueError(f'{self.variant_id}: a chain of {self.length} has no {role!r} kernel.')
        identity = [SCHEMA_VERSION, part, compiler, self.variant_id, role, self.coordinate]
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]


def kernel_specialization(inst) -> KernelSpecialization:
    header = next((_TEMPLATES / 'nnet_utils').rglob(inst.variant.graph_header), None)
    if header is None:
        raise ValueError(f'{inst.name}: no kernel sources hold its graph header {inst.variant.graph_header!r}.')
    return KernelSpecialization(
        variant_id=inst.variant.variant_id,
        kernel=header.parent.name,
        template=inst.variant.param_template,
        length=int(inst.config.parallelism.cas_length),
        **_schedule(inst),
    )


def _schedule(inst) -> Dict[str, Any]:
    """The instance's cost features, the named workload fields its complete kernel parameters hold, and its group:
    every other field, but those its op type's spec names as not setting the kernel's code."""
    spec = DESCRIPTORS.get(inst.variant.op_type)
    if spec is None:
        return {'coordinate': None, 'group': None, 'features': None, 'trips': None, 'defaults': {}}
    params = _flat(_canonical(inst.variant.kernel_params(inst.node, inst.config)))
    features = {path: int(params[path]) for path in spec.features if path in params}
    not_code = (*NOT_CODE, *spec.not_code)
    group = {path: value for path, value in params.items() if path not in features and _sets_code(path, not_code)}
    return {
        'coordinate': json.dumps({**group, **features}, sort_keys=True),
        'group': json.dumps(group, sort_keys=True),
        'features': features,
        'trips': tuple(int(trip) for trip in spec.trips(params)),
        'defaults': {path: value for path, value in _defaults(inst.config).items() if path in group},
    }


def _defaults(config: Any, path: str = '') -> Dict[str, Any]:
    """The default each field of a configuration declares, by its path among the flattened kernel parameters, a
    nested configuration's included: what the kernels calibrated before a field existed ran as."""
    found = {}
    for field in dataclasses.fields(config):
        at = f'{path}.{field.name}' if path else field.name
        value = getattr(config, field.name)
        if dataclasses.is_dataclass(value):
            found.update(_defaults(value, at))
        elif field.default is not dataclasses.MISSING:
            found.update(_flat(_canonical(field.default), at))
        elif field.default_factory is not dataclasses.MISSING:
            found.update(_flat(_canonical(field.default_factory()), at))
    return found


def _flat(value: Any, path: str = '') -> Dict[str, Any]:
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in _flat(item, f'{path}.{key}' if path else key).items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in _flat(item, f'{path}.{i}').items()}
    return {path: value}


@lru_cache(maxsize=None)
def _sets_code(path: str, not_code: Tuple[str, ...]) -> bool:
    return not any(_under(path, pattern) for pattern in not_code)


def _under(path: str, pattern: str) -> bool:
    """Whether `path` is `pattern` or inside it, a `*` standing for one name."""
    parts, wanted = path.split('.'), pattern.split('.')
    return len(parts) >= len(wanted) and all(fnmatch.fnmatchcase(p, w) for p, w in zip(parts, wanted))


def _canonical(value: Any) -> Any:
    if isinstance(value, AIEDataType):  # its storage width is what the kernel is compiled for
        return {**{f.name: _canonical(getattr(value, f.name)) for f in dataclasses.fields(value)}, 'width': value.width}
    if dataclasses.is_dataclass(value):
        return {field.name: _canonical(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, np.ndarray):  # constant tables a kernel is built with
        return _canonical(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _canonical(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f'no canonical form for a schedule parameter of type {type(value).__name__}.')
