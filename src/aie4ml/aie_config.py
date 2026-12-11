"""AIEConfig: the options a model's configuration may set (`OPTIONS`), beside the device's facts (`device_catalog`); any
other key is an error. An option is resolved where it is read, as a configuration may change between pipeline runs."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any, Callable, Dict, Tuple

from .device_catalog import device_keys

PL_TARGETS = ('aie', 'hardware')
PL_MEMORIES = ('uram', 'bram')
PL_DATA_MOVER_MODES = ('benchmark', 'memory_stream', 'external_stream')

# The search budgets each Effort sets, unless the config names one. SearchTime and PlacerTime are CP-SAT deterministic
# time per solve, about a second of one worker each however loaded the machine; placement also stops at as many seconds.
EFFORT = {
    'quick': {'SearchTime': 75, 'SearchBuilds': 2, 'SearchRefusals': 16, 'PlacerTime': 100},
    'default': {'SearchTime': 300, 'SearchBuilds': 4, 'SearchRefusals': 64, 'PlacerTime': 400},
    'thorough': {'SearchTime': 1200, 'SearchBuilds': 16, 'SearchRefusals': 256, 'PlacerTime': 1600},
}


def _positive(kind: type) -> Callable[[str, Any], Any]:
    def checked(name: str, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, kind) or value <= 0:
            what = 'integer' if kind is Integral else 'number'
            raise ValueError(f'AIEConfig.{name}={value!r} must be a positive {what}.')
        return int(value) if kind is Integral else float(value)

    return checked


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f'AIEConfig.{name}={value!r} must be True or False.')
    return value


def _one_of(values: Tuple[str, ...]) -> Callable[[str, Any], str]:
    def checked(name: str, value: Any) -> str:
        word = str(value).lower()
        if word not in values:
            raise ValueError(f'AIEConfig.{name}={value!r}; expected one of {list(values)}.')
        return word

    return checked


def _optimize(name: str, value: Any) -> str:
    from .passes.ranking import MODES  # passes import this module

    return _one_of(MODES)(name, value)


# Each option's default and check. A None default is resolved on read: MaxTiles to the placement region, a search
# budget to its Effort's.
OPTIONS: Dict[str, Tuple[Any, Callable[[str, Any], Any]]] = {
    'Iterations': (8, _positive(Integral)),  # inferences per graph run
    'Optimize': ('resource', _optimize),
    'Tradeoff': (True, _flag),
    'MaxTiles': (None, _positive(Integral)),
    'Effort': ('default', _one_of(tuple(EFFORT))),
    'SearchTime': (None, _positive(Real)),
    'SearchBuilds': (None, _positive(Integral)),
    'SearchRefusals': (None, _positive(Integral)),
    'PlacerTime': (None, _positive(Real)),
    'Target': ('aie', _one_of(PL_TARGETS)),
    'PLMemory': ('uram', _one_of(PL_MEMORIES)),
    'PLDataMoverMode': ('benchmark', _one_of(PL_DATA_MOVER_MODES)),
    'EnablePLTiming': (False, _flag),
}


def check(config: Dict[str, Any], device) -> None:
    unknown = sorted(set(config) - set(OPTIONS) - device_keys())
    if unknown:
        raise ValueError(
            f'AIEConfig has no option {", ".join(map(repr, unknown))}: its options are {", ".join(OPTIONS)}, beside '
            "the device's facts (aie_devices.json)."
        )
    for name in OPTIONS:
        _read(config, device, name)


def configured(ctx, name: str) -> Any:
    return _read(ctx.aie_config, ctx.device, name)


def _read(config: Dict[str, Any], device, name: str) -> Any:
    default, checked = OPTIONS[name]
    if name in config and config[name] is not None:
        return checked(name, config[name])
    if name in EFFORT['default']:
        return EFFORT[_read(config, device, 'Effort')][name]
    if name == 'MaxTiles':
        return (device.columns - device.column_start) * (device.rows - device.row_start)
    return default
