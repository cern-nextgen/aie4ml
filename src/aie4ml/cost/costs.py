"""The cycle costs every timing in aie4ml reads -- the design search's, placement's, a placed design's and
`estimate`'s -- from one place: a kernel's from its generation's calibrated cost model (`ARTIFACTS`) where that covers
the kernel, else from the analytic estimate (`analytic`), which then says why; a handoff's from the device's rates and
the cost model's setups, else the setups measured here; composed along a placed design's plan by `design.timing`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..utils import sanitize_identifier
from . import analytic
from .chain import Link, first_call
from .design import Chain, Transport, graph_edges, port_bytes, timing
from .proxy import KernelCost, KernelProxy, cascade_timeline
from .specialization import installed_compiler, kernel_specialization

LEVELS = ('low', 'cycles', 'high')  # a kernel's cycles at the low end of its empirical range, its point, its high end
ARTIFACTS = Path(__file__).parent / 'artifacts'  # one calibrated cost model per generation: <generation>.json
# Handoff setups where no cost model is calibrated, measured on AIE-ML and AIE-MLv2 (hand-over benchmarks): a
# memory-tile hand-over takes its writer's and its reader's port bytes at the stream rate and a setup per copy; a
# shared buffer's lock hand-over about 13 cycles.
MEASURED_SETUPS = {'boundary': 0.0, 'lock': 13.0, 'dma': 60.0}


@dataclass(frozen=True)
class Costs:
    """A device's cycle costs: `proxy` its generation's calibrated cost model, None where none is shipped."""

    device: Any
    proxy: Optional[KernelProxy]
    link: Link
    transport: Transport

    def chains(self, inst) -> Dict[str, List[Chain]]:
        """The instance's chains of kernels, named as the compiler names them, at each of `LEVELS`."""
        parallelism = inst.config.parallelism
        count, length = int(parallelism.cas_num), int(parallelism.cas_length)
        graph = sanitize_identifier(inst.name)
        names = [[f'{graph}.kk[{chain * length + position}]' for position in range(length)] for chain in range(count)]
        roles, by_role, _ = self._calibrated(inst)
        if by_role is None:  # every stage of a call takes the whole call: the analytic estimate does not split it
            cycles = float(analytic.kernel_cycles(inst, self.device))
            chains = [Chain(blocks, [[(cycles, 'end')]] * length, [0.0] * length) for blocks in names]
            return dict.fromkeys(LEVELS, chains)
        kernels = [by_role[role] for role in roles]
        wrappers = [cost.wrapper for cost in kernels]
        by_level = {}
        for level in LEVELS:
            timelines = [
                [(getattr(cost, level), 'end')]
                if role == 'single'
                else cascade_timeline(getattr(cost, level), *cost.cascade, role != 'first', role != 'last')
                for cost, role in zip(kernels, roles)
            ]
            by_level[level] = [Chain(blocks, timelines, wrappers) for blocks in names]
        return by_level

    def call(self, inst) -> Tuple[int, int]:
        """One call of the instance's kernels at the point estimate: the latency it adds, from its first stage
        starting to its last finishing, and its steady cycles per call as `design.timing` times its chains, no more
        than that latency, which a chain's fill lengthens."""
        chain = self.chains(inst)['cycles'][0]
        return round(first_call(chain.timelines, chain.wrappers, self.link)), round(chain.interval(self.link))

    def uncalibrated(self, instances) -> Dict[str, Tuple[str, ...]]:
        """The instances the analytic estimate times, by why the cost model does not."""
        names: Dict[str, List[str]] = {}
        for inst in instances:
            reason = self._calibrated(inst)[2]
            if reason is not None:
                names.setdefault(reason, []).append(inst.name)
        return {reason: tuple(found) for reason, found in names.items()}

    def leg(self, leg, realization: str, shared: bool, execution) -> Tuple[int, int]:
        """(latency, interval) a transport leg adds, as `design.timing` composes its copies: nothing where its kernels
        share one buffer (its lock `timing` adds); else a copy of each end's port into and out of a memory tile, or
        one DMA copy or stream of the consumer's, each its setup and its bytes at its path's rate -- a graph input's
        or output's the boundary's."""
        transport = self.transport
        if shared:
            return 0, 0
        inward, outward = leg.producer.node is None, leg.consumer is None or leg.consumer.node is None

        def bytes_of(end, raw: bool = False) -> int:
            return port_bytes(execution.get(end.node.name), end.tensor, raw)

        if realization == 'memtile':  # a graph end's copy moves the kernel end's share of the tensor
            into = bytes_of(leg.consumer, True) if inward else bytes_of(leg.producer)
            out_of = bytes_of(leg.producer, True) if outward else bytes_of(leg.consumer)
            copies = [
                (into, inward, transport.setup(inward, False)),
                (out_of, outward, transport.setup(False, outward)),
            ]
        else:
            nbytes = bytes_of(leg.producer, True) if outward else bytes_of(leg.consumer, inward)
            copies = [(nbytes, inward or outward, transport.setup(inward, outward))]
        held = [nbytes / transport.rate(boundary) for nbytes, boundary, _ in copies]
        return round(sum(setup for *_, setup in copies) + sum(held)), round(max(held))

    def timing(self, ir, level: str = 'cycles') -> Tuple[float, float]:
        """A placed design's first-inference latency and steady interval along its physical plan (`design.timing`), its
        kernels at `level` of their cycles (`LEVELS`)."""
        chains = [chain for inst in ir.execution for chain in self.chains(inst)[level]]
        return timing(chains, graph_edges(ir.execution, ir.physical), self.link, self.transport)

    def _calibrated(self, inst) -> Tuple[Tuple[str, ...], Optional[Dict[str, KernelCost]], Optional[str]]:
        """The instance's kernels' cascade roles and their calibrated costs by role; or no costs, and why."""
        if self.proxy is None:
            return (), None, f'no cost model is calibrated for {self.device.generation}.'
        spec = kernel_specialization(inst)
        if spec.group is None:
            return (), None, f'{inst.variant.op_type} has no cost descriptor.'
        by_role = {role: self.proxy.cost(spec, role) for role in set(spec.roles)}
        refused = sorted({cost.refusal for cost in by_role.values() if cost.refusal})
        if refused:
            return spec.roles, None, '; '.join(refused)
        words = sorted({cost.cascade[0] for cost in by_role.values() if cost.cascade})
        if len(words) > 1:  # each role's words are fitted apart: kernels that disagree make no chain to time
            return spec.roles, None, f'its chain roles move {words} cascade words, not one count.'
        return spec.roles, by_role, None


def costs(device, proxy: Optional[KernelProxy] = None) -> Costs:
    """The device's costs by the cost model `proxy`, by default the one shipped for its generation, if any. A cost
    model's cycles serve every part of its generation, which runs the same cores; the rates are the part's own."""
    proxy = proxy or shipped(device.generation)
    if proxy is not None and proxy.generation != device.generation:
        raise ValueError(f'the cost model was calibrated for {proxy.generation}, not {device.generation}.')
    stream = device.stream_switch_width_bits / 8
    boundary = min(device.plio_width_bits / 8 * device.pl_clock_mhz / device.aie_clock_mhz, stream)
    setups = proxy.transport if proxy is not None else MEASURED_SETUPS
    link = Link(proxy.link_latency if proxy is not None else 0, device.cascade_words_in_flight)
    return Costs(device, proxy, link, Transport(stream, boundary, **setups))


@lru_cache(maxsize=None)
def shipped(generation: str) -> Optional[KernelProxy]:
    """The cost model shipped for a generation; None where none is calibrated."""
    path = ARTIFACTS / f'{generation.lower()}.json'
    if not path.exists():
        return None
    proxy = KernelProxy.load(path)
    compiler = installed_compiler(generation)
    if compiler is not None and compiler != proxy.compiler:
        warnings.warn(f'the cost model was calibrated with AIE compiler {proxy.compiler}; Vitis here ships {compiler}.')
    return proxy
