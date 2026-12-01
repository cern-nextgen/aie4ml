"""How long the design search may take (AIEConfig `Effort`): the budgets of its solves and builds."""

from __future__ import annotations

# Each budget at each AIEConfig Effort, which a budget AIEConfig names overrides. SearchTime and PlacerTime are the
# solver's deterministic time per solve of the design search and of placement (about a second of one worker's search
# each, the same however loaded the machine; placement's also its seconds at most); SearchBuilds and SearchRefusals
# the designs of a graph the search builds, and a check refuses once built, at most.
EFFORT = {
    'quick': {'SearchTime': 75, 'SearchBuilds': 2, 'SearchRefusals': 16, 'PlacerTime': 100},
    'default': {'SearchTime': 300, 'SearchBuilds': 4, 'SearchRefusals': 64, 'PlacerTime': 400},
    'thorough': {'SearchTime': 1200, 'SearchBuilds': 16, 'SearchRefusals': 256, 'PlacerTime': 1600},
}


def effort(ctx) -> str:
    """The AIEConfig Effort the search runs at (`EFFORT`)."""
    level = ctx.aie_config.get('Effort', 'default')
    if level not in EFFORT:
        raise ValueError(f'AIEConfig Effort={level!r}; expected one of {list(EFFORT)}.')
    return level


def budget(ctx, name: str) -> float:
    """AIEConfig `name`, or its value at AIEConfig Effort (`EFFORT`)."""
    if 'PlacerSeconds' in ctx.aie_config:
        raise ValueError('AIEConfig PlacerSeconds is replaced by PlacerTime, the deterministic time a placement takes.')
    value = float(ctx.aie_config.get(name, EFFORT[effort(ctx)][name]))
    if value <= 0:
        raise ValueError(f'AIEConfig {name}={value:g} must be positive.')
    return value
