"""The stream ends under the array -- each memory-tile buffer's memory tile and each PLIO's shim column -- chosen here
with their streams' routes, and pinned: the buffers in graph_plan.h, the PLIOs in app.cpp. Left to the AIE compiler,
two buffers may share a column whose ports their streams overfill, and PLIOs sit packed from the first PL column, their
streams crossing the shim row the memory tiles' also take, which only its router finds out.

A buffer takes a memory tile of its own, and the next ones in its row where its ports outnumber a tile's DMA channels
(`routing.memtile_tile`), so every tile's channels and BDs are its buffer's alone, as verification counts them; in a
column within one of the tiles it streams from and to. A PLIO takes a column with a PL interface
(`DeviceSpec.pl_columns`), as many each way as one column carries (`DeviceSpec.plios_per_shim`). All are placed at once
with a candidate route for each stream (`routing._candidates`), within every switch link's ports, crossing the fewest
links. Where no placement fits, the design is refused: the AIE compiler's would not route either.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple

from ...errors import ConfigRefused
from ...ir import get_backend_context
from ...ir.plan import PLIO
from ..base import AIEPass
from ..cpsat import cp_model
from .routing import MEMTILE_ROW, SHIM_ROW, Unplaced, _candidates, ordered, plan_streams

Tile = Tuple[int, int]
# A solve keeps the best placement found in this deterministic time; its one worker decides alike every run.
_SOLVE_TIME = 10.0


class PlaceStreamEnds(AIEPass):
    def __init__(self):
        self.name = 'place_stream_ends'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        plan = ctx.ir.physical.plan
        buffers = plan.get('buffers', [])
        for buffer in buffers:
            buffer.pop('place', None)
        plan.pop('plio_columns', None)
        tiles = _placement(ctx, buffers)
        for buffer in buffers:
            col, row = tiles[buffer['name']]
            nbytes = int(buffer['bytes'])
            # its copies back to back, as the AIE compiler lays them
            offsets = [copy * nbytes for copy in range(int(buffer['num_buffers']))]
            buffer['place'] = {'col': col, 'row': row, 'offsets': offsets}
        columns = {}
        for name, count in (('ifm', plan['graph_input_count']), ('ofm', plan['graph_output_count'])):
            ends = [f'{name}[{port}]' for port in range(int(count))]
            if any(end not in tiles for end in ends):
                raise RuntimeError(f'PLIOs {[end for end in ends if end not in tiles]} carry no stream of the plan.')
            columns[name] = [tiles[end][0] for end in ends]
        plan['plio_columns'] = columns
        return True


def _placement(ctx, buffers) -> Dict[str, Tile]:
    """Each buffer's first memory tile and each PLIO's shim tile, by name: of the placements whose streams fit, the
    one crossing fewest switch links."""
    device = ctx.device
    ports = device.stream_switch_ports
    streams = plan_streams(ctx)
    near = defaultdict(set)  # each buffer's columns of the tiles it streams from and to
    for source, targets in streams.values():
        for target in targets:
            for end, other in ((source, target), (target, source)):
                if isinstance(end, Unplaced) and not isinstance(other, Unplaced):
                    near[end.end].add(other[0])

    model = cp_model.CpModel()
    places: Dict[str, Dict[Tile, object]] = {}  # each end's tiles it may take: the literal taking it
    first: Dict[Tuple[str, int, int], cp_model.IntVar] = {}  # (buffer, col, row): its first tile
    holders = defaultdict(list)  # each memory tile's buffers that would take it
    columns = range(device.column_start, device.columns)
    for buffer in buffers:
        name = buffer['name']
        memtile, channels = device.memtile, device.memtile_dma.channels
        if int(buffer['num_buffers']) * int(buffer['bytes']) > memtile.bytes:
            raise ConfigRefused(
                f"{name}: {buffer['num_buffers']} copies of {buffer['bytes']} B, beyond a memory tile's "
                f'{memtile.bytes} B.'
            )
        width = -(-max(len(buffer['writers']), len(buffer['readers'])) // channels)
        places[name] = {}
        for col in columns:
            if col + width - 1 not in columns or (near[name] and min(abs(col - c) for c in near[name]) > 1):
                continue
            rows = [model.NewBoolVar('') for _ in range(memtile.rows)]
            for row, at in enumerate(rows):
                first[name, col, row] = at
                for step in range(width):
                    holders[col + step, row].append(at)
            places[name][col, MEMTILE_ROW] = model.NewBoolVar('')
            model.Add(sum(rows) == places[name][col, MEMTILE_ROW])
        model.AddExactlyOne(places[name].values())
    for held in holders.values():
        model.AddAtMostOne(held)

    plios = sorted(
        {
            end.end
            for source, targets in streams.values()
            for end in (source, *targets)
            if isinstance(end, Unplaced) and PLIO.match(end.end)
        }
    )
    shim = defaultdict(list)  # (inputs or outputs, column): the PLIOs that would take it
    for plio in plios:
        kind = 'inputs' if PLIO.match(plio)['name'] == 'ifm' else 'outputs'
        places[plio] = {(col, SHIM_ROW): model.NewBoolVar('') for col in device.pl_columns}
        model.AddExactlyOne(places[plio].values())
        for (col, _), at in places[plio].items():
            shim[kind, col].append(at)
    for (kind, _), held in shim.items():
        if len(held) > device.plios_per_shim[kind]:
            model.Add(sum(held) <= device.plios_per_shim[kind])

    crossing: Dict[Tuple[str, tuple], cp_model.IntVar] = {}  # (stream, link): the stream crosses the link
    load = defaultdict(list)

    def options(end) -> Dict[Tile, object]:
        """The tiles an end may take, and the literal taking each: 1 where it is placed."""
        if not isinstance(end, Unplaced):
            return {end: 1}
        return {(col + end.offset, row): at for (col, row), at in places[end.end].items()}

    def both(a, b):
        """A literal holding where `a` and `b` hold."""
        if isinstance(a, int):  # 1: placed
            return b
        if isinstance(b, int):
            return a
        held = model.NewBoolVar('')
        model.AddImplication(held, a)
        model.AddImplication(held, b)
        model.Add(held >= a + b - 1)
        return held

    def route(stream, source, target, chosen) -> None:
        """One of the branch's candidate routes where `chosen` holds."""
        picks = []
        for candidate in _candidates(source, target, device.columns):
            pick = model.NewBoolVar('')
            picks.append(pick)
            for link in candidate:
                if (stream, link) not in crossing:
                    crossing[stream, link] = model.NewBoolVar('')
                    load[link].append(crossing[stream, link])
                model.AddImplication(pick, crossing[stream, link])
        model.Add(sum(picks) == chosen)

    for stream, (source, targets) in streams.items():
        for target in ordered(targets):
            if all(isinstance(end, Unplaced) and not PLIO.match(end.end) for end in (source, target)):
                raise RuntimeError(f'{stream}: a stream from one memory-tile buffer to another.')
            for source_tile, source_at in options(source).items():
                for target_tile, target_at in options(target).items():
                    route(stream, source_tile, target_tile, both(source_at, target_at))
    for link, crossed in load.items():
        if len(crossed) > ports[link[2]]:
            model.Add(sum(crossed) <= ports[link[2]])
    model.Minimize(sum(crossing.values()))

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    # every constraint in the relaxation: its bound proves the best placement in well under a second, where the default
    # level leaves it unproven at the end of the time
    solver.parameters.linearization_level = 2
    solver.parameters.max_deterministic_time = _SOLVE_TIME
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        found = 'none exists' if status == cp_model.INFEASIBLE else f'none found in deterministic time {_SOLVE_TIME}'
        raise ConfigRefused(
            f'stream ends under the array: no placement of the {len(buffers)} memory-tile buffers, each on memory '
            f"tiles of its own in a column within one of its streams' tiles, and the {len(plios)} PLIOs, at most "
            f"{device.plios_per_shim['inputs']} in and {device.plios_per_shim['outputs']} out a PL column, routes "
            f"every stream within the switches' ports ({found})."
        )
    tiles = {name: (col, row) for (name, col, row), at in first.items() if solver.Value(at)}
    tiles.update((plio, tile) for plio in plios for tile, at in places[plio].items() if solver.Value(at))
    return tiles
