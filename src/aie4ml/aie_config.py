"""AIEConfig: what a model's configuration may ask of the compiler -- each option with its default and the values it
takes (`OPTIONS`), read through `configured` -- beside the device's facts, which the catalog gives (`device_catalog`)
and a config may override by name. Any other key is an error (`check`), so a misspelt option is never silently unread.
A context's configuration may change between runs of the pipeline, which checks it again; an option is resolved from
it where it is read."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any, Callable, Dict, Optional, Tuple

from .device_catalog import device_keys

# Hardware emission (`system_plan`): what the project targets, the PL memory its data movers stage in, and the movers.
PL_TARGETS = ('aie', 'hardware')
PL_MEMORIES = ('uram', 'bram')
PL_DATA_MOVER_MODES = ('benchmark', 'memory_stream', 'external_stream')

# Each budget of the design search (`passes.choose_parallelism`) at each Effort, which a budget the config names
# overrides. SearchTime and PlacerTime are the solver's deterministic time per solve of the design search and of
# placement (about a second of one worker's search each, the same however loaded the machine; placement's also its
# seconds at most); SearchBuilds and SearchRefusals the designs of a graph the search builds, and a check refuses once
# built, at most.
EFFORT = {
    'quick': {'SearchTime': 75, 'SearchBuilds': 2, 'SearchRefusals': 16, 'PlacerTime': 100},
    'default': {'SearchTime': 300, 'SearchBuilds': 4, 'SearchRefusals': 64, 'PlacerTime': 400},
    'thorough': {'SearchTime': 1200, 'SearchBuilds': 16, 'SearchRefusals': 256, 'PlacerTime': 1600},
}

RETIRED = {
    'BatchSize': "AIEConfig.BatchSize is not read: the batch is the leading axis of the model's input (with hls4ml, "
    'convert_from_keras_model(batch_size=...)).',
    'PlacerSeconds': 'AIEConfig.PlacerSeconds is replaced by PlacerTime, the deterministic time a placement takes.',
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


def _one_of(values: Tuple[str, ...], aliases: Optional[Dict[str, str]] = None) -> Callable[[str, Any], str]:
    def checked(name: str, value: Any) -> str:
        word = str(value).lower()
        word = (aliases or {}).get(word, word)
        if word not in values:
            raise ValueError(f'AIEConfig.{name}={value!r}; expected one of {list(values)}.')
        return word

    return checked


def _optimize(name: str, value: Any) -> str:
    from .passes.ranking import ALIASES, MODES  # the modes are the ranking's

    return _one_of(MODES, ALIASES)(name, value)


def _name(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f'AIEConfig.{name}={value!r} must be a name.')
    return value.lower()


# Each option: its default -- None where it has none (MaxTiles: the whole placement region; a search budget: its
# Effort's; ComputeDtype: the model's own precisions) -- and what checks a value given, returning it as read.
OPTIONS: Dict[str, Tuple[Any, Callable[[str, Any], Any]]] = {
    'Iterations': (8, _positive(Integral)),  # the inferences one run of the graph computes
    'Optimize': ('resource', _optimize),
    'Tradeoff': (True, _flag),
    'MaxTiles': (None, _positive(Integral)),
    'Effort': ('default', _one_of(tuple(EFFORT))),
    'SearchTime': (None, _positive(Real)),
    'SearchBuilds': (None, _positive(Integral)),
    'SearchRefusals': (None, _positive(Integral)),
    'PlacerTime': (None, _positive(Real)),
    'ComputeDtype': (None, _name),
    'Target': ('aie', _one_of(PL_TARGETS)),
    'PLMemory': ('uram', _one_of(PL_MEMORIES)),
    'PLDataMoverMode': ('benchmark', _one_of(PL_DATA_MOVER_MODES)),
    'EnablePLTiming': (False, _flag),
}


def check(config: Dict[str, Any], device) -> None:
    """Every key of `config` an option (`OPTIONS`) or a device fact (`device_catalog.device_keys`), and every option
    read from it valid."""
    for key, message in RETIRED.items():
        if key in config:
            raise ValueError(message)
    unknown = sorted(set(config) - set(OPTIONS) - device_keys())
    if unknown:
        raise ValueError(
            f'AIEConfig has no option {", ".join(map(repr, unknown))}: its options are {", ".join(OPTIONS)}, beside '
            "the device's facts (aie_devices.json)."
        )
    for name in OPTIONS:
        _read(config, device, name)


def configured(ctx, name: str) -> Any:
    """AIEConfig `name` as the compiler reads it: as the context's configuration gives it, or its default."""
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
