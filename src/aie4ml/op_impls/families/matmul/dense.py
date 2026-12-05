from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Dict

import numpy as np

from ....aie_types import FloatIntent, QuantIntent
from ....errors import ConfigRefused
from ....ir.graph import (
    VIEW_REGROUP_ROWS,
    ExecutionInstance,
    OpNode,
    has_input_role,
    input_tensor_for_role,
    shard_major_order,
)
from ....quant_utils import quantize_to_int
from ...base import (
    PING_PONG_BANKS,
    STACK_BANK_RESERVED_BYTES,
    BufferLocation,
    OpImplVariant,
    StreamLocation,
    cascade_locations,
    cascade_ports,
    rom_artifact,
)
from ...common_types import PORT_KIND_BUFFER, PORT_KIND_STREAM, PortBinding, PortMap
from ...registry import register_variant
from ...utils import ParallelismConfig, inherited_microtile
from ...utils.precision import (
    aie_rounding_token,
    aligned_sum_shifts,
    element_bytes,
    resolve_accumulator_output_shift,
    resolve_bias_dtype,
    resolve_exact_storage_dtype,
    resolve_operand_precision,
    resolve_output_scale_shift,
)
from .common import (
    bitwidths_supported,
    check_register_transpose,
    describe_inner_lhs_staging,
    describe_inner_output_staging,
    describe_outer_lhs_staging,
    describe_outer_output_staging,
    describe_stream_staging,
    np_bias_dtype_for_spec,
    np_dtype_for_spec,
    pack_as_float,
    pack_mmul_rhs_matrix,
    pack_vector_by_n_slice,
    requested_contract,
)
from .config import DenseConfig, DenseFlags, DensePoolConfig, DenseResidualConfig
from .resolver import _build_matmul_io_views, _resolve_parallelism, _resolve_tile_cfg, matmul_dims

POOL_SELECTOR_ROWS = 8  # code rows one selector product sums (dense_pool.cpp): the K of its M x 8 x N mmul


class _MatmulFamilyVariantBase(OpImplVariant):
    """Unregistered shared base for Dense and Matmul variants."""

    contract: ClassVar[str]
    supported_directives: ClassVar[frozenset] = frozenset({'parallelism', 'microtiling'})
    row_blocks: ClassVar[int] = 2  # row microtiles the kernel computes per step, where the tiling allows

    def _buffer_ports(self) -> bool:
        return self.input_port_kind == PORT_KIND_BUFFER and self.output_port_kind == PORT_KIND_BUFFER

    def _widest_row_blocks(self, device, microtiling, precision, accumulator_tag, tiling, relu=False) -> int:
        """The most row microtiles the kernel takes a step: four (the *_block4x2.cpp buffer kernels) where their 4x2
        block of int8 8x8x8 microtiles, eight int32 accumulators, fills the AIE-MLv2 register file; else its own.
        Not for a ReLU over a K slice of one aligned step: its max keeps every shift out of the stores, and the
        eight shifts of a block outweigh its few MACs, which the 2x2 block schedules better."""
        fits = (
            self.row_blocks == 2
            and self._buffer_ports()
            and device.generation == 'AIE-MLV2'
            and accumulator_tag == 'acc32'
            and int(precision['lhs'].width) == int(precision['rhs'].width) == 8
            and (microtiling.microtile_m, microtiling.microtile_k, microtiling.microtile_n) == (8, 8, 8)
            and not (relu and tiling.tile_inner_lhs <= 2 * microtiling.microtile_k)
        )
        return 4 if fits else self.row_blocks

    def work(self, node, config) -> int:
        lhs = config.io_views[input_tensor_for_role(node, 'lhs').name].tile
        return int(np.prod(lhs)) * int(config.io_views[node.outputs[0].name].tile[-1])

    def kernel_params(self, node, config):
        lhs_tensor = input_tensor_for_role(node, 'lhs')
        lhs_view = config.io_views[lhs_tensor.name]
        output_view = config.io_views[node.outputs[0].name]
        params = {f: getattr(config, f) for f in config.__dataclass_fields__}
        params.update(
            full_outer=self.kernel_outer_extent(lhs_view),
            full_inner_lhs=lhs_view.full_inner,
            full_inner_rhs=output_view.full_inner,
            tile_inner_lhs=lhs_view.tile_inner,
            tile_inner_rhs=output_view.tile_inner,
            tile_inner_lhs_raw=lhs_view.tile_raw_inner,
            tile_inner_rhs_raw=output_view.tile_raw_inner,
        )
        params['stream_in'] = self.input_port_kind == PORT_KIND_STREAM
        params['stream_out'] = self.output_port_kind == PORT_KIND_STREAM
        return params

    def kernel_outer_extent(self, lhs_view):
        """Rows this kernel loops over. Contract-specific: declared by each variant."""
        raise NotImplementedError

    def output_staging_contract(self, _node, config, _tensor_name: str):
        return str(config.parallelism.contract)


class _DenseVariantBase(_MatmulFamilyVariantBase):
    """Everything the dense variants share, independent of which contract they implement."""

    op_type = 'dense'
    supported_fusions = frozenset({'bias', 'relu', 'output_scale', 'apply_alpha'})
    kernel_transposes_microtile = True
    graph_header = 'dense_bias_relu_graph.h'
    graph_name = 'dense_bias_relu_graph'
    param_template = 'dense_bias_relu'
    plevel = 10

    def matches(self, node: OpNode, device, directives) -> bool:
        return requested_contract(node, directives) == self.contract and bitwidths_supported(node, device)

    def resolve(self, node: OpNode, device, directives, input_contracts) -> DenseConfig:
        parallel_cfg = dict(directives.get('parallelism') or {})
        precision, accumulator_tag = resolve_operand_precision(node, device)
        precision['bias'] = resolve_bias_dtype(node, precision)
        lhs_tensor = input_tensor_for_role(node, 'lhs')
        required_microtile = None
        producer_contract = input_contracts.get(lhs_tensor.name)
        # A hand-off with no memory tile to re-shard it (AIE1, or any stream port) takes the
        # producer's port count as its cas_length and, for buffers, inherits its microtile.
        direct_only = not device.has_memtile or self.input_port_kind == PORT_KIND_STREAM
        if direct_only and self.contract == 'inner' and producer_contract is not None:
            if producer_contract.contract != 'inner':
                raise ConfigRefused(
                    f'{node.name}: dense inner contract cannot directly consume producer '
                    f'{producer_contract.contract!r} staging.'
                )
            required_cas_length = len(producer_contract.port_staging)
            requested_cas_length = parallel_cfg.get('cas_length')
            if requested_cas_length is not None and int(requested_cas_length) != required_cas_length:
                raise ConfigRefused(
                    f'{node.name}: cas_length={requested_cas_length} conflicts with the producer port count '
                    f'{required_cas_length} required for a direct hand-off without a memory tile.'
                )
            parallel_cfg['cas_length'] = required_cas_length
            required_microtile = inherited_microtile(node, input_contracts)

        fused_act = node.attributes.get('fused_activation')
        use_relu = fused_act is not None and fused_act.activation == 'relu'
        # A kernel of one row block pays for every row of its microtile, so it takes the fewest rows the part
        # offers -- unless its producer writes a microtile the part also offers, which keeps the hand-off direct.
        one_block = self.row_blocks == 1
        microtiling = _resolve_tile_cfg(
            node,
            device,
            precision['lhs'],
            precision['rhs'],
            directives.get('microtiling'),
            required_lhs_microtile=required_microtile,
            preferred_lhs_microtile=inherited_microtile(node, input_contracts) if one_block else None,
            fewest_rows=one_block,
        )
        tiling = _resolve_parallelism(
            node,
            device,
            microtiling,
            precision,
            self.contract,
            parallel_cfg=parallel_cfg,
            row_blocks=self.row_blocks,
            # dense_vector.cpp, a buffer kernel, takes a chain whose rows the two-block kernel cannot hold
            one_block_chains=self._buffer_ports(),
            widest_row_blocks=lambda tiling: self._widest_row_blocks(
                device, microtiling, precision, accumulator_tag, tiling, relu=use_relu
            ),
        )
        io_views = _build_matmul_io_views(node, microtiling, tiling)
        check_register_transpose(node, io_views, device)
        # K stored shard by shard is still K: the kernel reduces over it whatever its order, so the weight rows
        # follow it (see pack) and every tiling of it stays legal.
        lhs_inner_shards = producer_contract.inner_shards if producer_contract is not None else None
        if lhs_inner_shards is not None and io_views[lhs_tensor.name].is_transposed:
            raise ConfigRefused(
                f'{node.name}: a transposed view of {lhs_tensor.name!r} reduces over another axis than the one its '
                'producer stores shard by shard.'
            )

        rhs_tensor = input_tensor_for_role(node, 'rhs')
        is_float = isinstance(lhs_tensor.precision, FloatIntent)

        # the accumulators convert to the rows' lane: the output's, or the one a fused pool or residual reads them in
        fused = node.attributes.get('fused_pool') or node.attributes.get('fused_residual')
        rows_precision = node.outputs[0].precision if fused is None else fused.input_precision
        shift = (
            0
            if is_float
            else resolve_accumulator_output_shift(lhs_tensor.precision, rows_precision, rhs_tensor.precision)
        )
        shift += resolve_output_scale_shift(node, is_float=is_float)

        return DenseConfig(
            precision=precision,
            parallelism=ParallelismConfig(
                cas_length=tiling.cas_length, cas_num=tiling.cas_num, contract=tiling.contract
            ),
            microtiling=microtiling,
            io_views=io_views,
            shift=shift,
            accumulator_tag=accumulator_tag,
            rounding_mode='conv_even' if is_float else aie_rounding_token(precision['output']),
            bank_mem_bytes=int(device.bank_mem_bytes),
            alternating_horizontal=device.alternating_horizontal,
            flags=DenseFlags(
                use_relu=use_relu,
                transpose_lhs=io_views[lhs_tensor.name].is_transposed,
                use_bias=has_input_role(node, 'bias'),
            ),
            lhs_inner_shards=lhs_inner_shards,
            row_blocks=tiling.row_blocks,
        )

    def input_inner_shards(self, node, config, tensor_name):
        return config.lhs_inner_shards if tensor_name == input_tensor_for_role(node, 'lhs').name else None

    def _quantize_weight_bias(self, inst: ExecutionInstance):
        """Quantize the weight matrix and bias vector; shared by every dense contract."""
        node = inst.node
        input_tensor, weight_tensor = input_tensor_for_role(node, 'lhs'), input_tensor_for_role(node, 'rhs')
        bias_tensor = input_tensor_for_role(node, 'bias') if has_input_role(node, 'bias') else None

        wi = weight_tensor.precision
        if isinstance(wi, FloatIntent):
            W = pack_as_float(weight_tensor.data, wi.format)
            b = np.asarray(bias_tensor.data, dtype=np.float32) if bias_tensor is not None else None
        else:
            W = quantize_to_int(
                weight_tensor.data,
                wi.frac,
                wi.width,
                signed=wi.signed,
                rounding_mode=wi.rounding,
                saturation_mode=wi.saturation,
            )
            if bias_tensor is not None:
                bi = bias_tensor.precision
                accum_frac = input_tensor.precision.frac + wi.frac
                b = quantize_to_int(
                    bias_tensor.data,
                    accum_frac,
                    32,
                    signed=bi.signed,
                    rounding_mode=bi.rounding,
                    saturation_mode=bi.saturation,
                )
            else:
                b = None

        W = np.asarray(W)
        if W.ndim < 2:
            raise ValueError(f'{inst.name}: weight matrix must have at least 2 dimensions, got {W.ndim}.')
        shards = inst.config.lhs_inner_shards
        if shards is not None:
            W = np.take(W, shard_major_order(W.shape[-2], *shards), axis=-2)
        return W, b, int(W.shape[-2]), int(W.shape[-1])

    def buffer_locations(self, _node, config, anchor_row):
        return cascade_locations(config, anchor_row)

    def get_artifacts(self, inst: ExecutionInstance):
        p = inst.config
        output_view = p.io_views[inst.node.outputs[0].name]
        packed_bias = inst.artifacts.get('packed_bias')
        if packed_bias is None:
            # Dense graph always exposes a bias RTP port; feed explicit zeros for biasless layers.
            packed_bias = np.zeros(
                (int(p.parallelism.cas_num), output_view.tile_inner),
                dtype=np_bias_dtype_for_spec(p.precision['bias']),
            )
        return [
            rom_artifact(inst, 'weights', '2d', inst.artifacts['packed_weights'], p.precision['rhs'], 'wts'),
            rom_artifact(inst, 'bias', '1d', packed_bias, p.precision['bias'], 'bias'),
        ]

    def validate_config(self, node: OpNode, config: DenseConfig, _device) -> None:
        if config.shift < 0:
            raise ValueError(f'{node.name}: dense accumulator output shift must be non-negative, got {config.shift}.')

    def build_ports(self, node: OpNode, config: DenseConfig):
        cas_length = int(config.parallelism.cas_length)
        cas_num = int(config.parallelism.cas_num)
        if config.parallelism.contract == 'outer':
            lhs_endpoints = tuple((f'kk[{port}].in[0]',) for port in range(cas_length * cas_num))
        else:
            lhs_endpoints = tuple(
                tuple(f'kk[{chain * cas_length + port}].in[0]' for chain in range(cas_num))
                for port in range(cas_length)
            )
        out_endpoints = tuple((f'kk[{chain * cas_length + cas_length - 1}].out[0]',) for chain in range(cas_num))
        lhs_tensor = input_tensor_for_role(node, 'lhs')
        return PortMap(
            inputs={lhs_tensor.name: PortBinding('in1', len(lhs_endpoints), self.input_port_kind, lhs_endpoints)},
            outputs={node.outputs[0].name: PortBinding('out1', cas_num, self.output_port_kind, out_endpoints)},
        )


@register_variant
class DenseOpImplVariant(_DenseVariantBase):
    """Dense with the output features partitioned across cascade chains ('inner' contract)."""

    variant_id = 'dense.b.r.v1'
    contract = 'inner'

    def kernel_outer_extent(self, lhs_view):
        return lhs_view.compacted_full_outer

    def describe_input_staging(self, _node, config, tensor_name, port):
        return describe_inner_lhs_staging(config.io_views[tensor_name], port)

    def describe_output_staging(self, _node, config, tensor_name, port):
        return describe_inner_output_staging(config.io_views[tensor_name], port)

    def pack(self, inst: ExecutionInstance) -> Dict[str, Any]:
        # 'inner': cas_num slices the columns, so chain c owns weight/bias columns
        # [c*N_slice, (c+1)*N_slice) -- which is exactly what the packers lay out.
        p = inst.config
        W, b, n_in, n_out = self._quantize_weight_bias(inst)
        lhs_view = p.io_views[inst.node.inputs[0].name]
        output_view = p.io_views[inst.node.outputs[0].name]

        packed_W = pack_mmul_rhs_matrix(
            W,
            K=n_in,
            N=n_out,
            K_slice=lhs_view.tile_inner,
            N_slice=output_view.tile_inner,
            microtile_k=p.microtiling.microtile_k,
            microtile_n=p.microtiling.microtile_n,
            cas_length=p.parallelism.cas_length,
            cas_num=p.parallelism.cas_num,
            dtype=np_dtype_for_spec(p.precision['rhs']),
        )
        packed_B = (
            pack_vector_by_n_slice(
                b,
                N=n_out,
                N_slice=output_view.tile_inner,
                cas_num=p.parallelism.cas_num,
                dtype=np_bias_dtype_for_spec(p.precision['bias']),
            )
            if b is not None
            else None
        )
        return {'packed_weights': packed_W, 'packed_bias': packed_B}


@register_variant
class DenseVectorOpImplVariant(DenseOpImplVariant):
    """Dense whose LHS rows fit one row microtile -- a single sample -- computing one row block per step
    (dense_vector.cpp): the second row block the 2x2 register block pads to is neither computed nor moved."""

    variant_id = 'dense.b.r.vector.v1'
    row_blocks = 1
    plevel = 20

    def matches(self, node: OpNode, device, directives) -> bool:
        if not super().matches(node, device, directives):
            return False
        precision, _ = resolve_operand_precision(node, device)
        block = _resolve_tile_cfg(
            node, device, precision['lhs'], precision['rhs'], directives.get('microtiling'), fewest_rows=True
        )
        dims = matmul_dims(node)
        return dims.outer * dims.rows <= block.microtile_m


@register_variant
class DensePoolOpImplVariant(DenseOpImplVariant):
    """Dense fused with a pool over runs of its rows (dense_pool.cpp): each output row the average or the sum of a run,
    as a model over sets pools each set's elements. A step computes whole row microtiles as dense_bias_relu.cpp does,
    and the chain's last kernel sums their codes; the rows may arrive regrouped (VIEW_REGROUP_ROWS)."""

    variant_id = 'dense.b.r.pool.v1'
    supported_fusions = DenseOpImplVariant.supported_fusions | {'average_pool', 'sum_pool'}
    supported_output_views = frozenset({VIEW_REGROUP_ROWS})
    graph_name = 'dense_pool_graph'

    def matches(self, node: OpNode, device, directives) -> bool:
        return super().matches(node, device, directives) and 'fused_pool' in node.attributes

    def validate_config(self, node: OpNode, config: DenseConfig, device) -> None:
        """Lanes that define the pool exactly, and steps whose rows lie in one run, which a selector product sums
        POOL_SELECTOR_ROWS code rows at a time, or as many as a step has."""
        super().validate_config(node, config, device)
        _pool_shift(node)
        step = int(config.row_blocks) * int(config.microtiling.microtile_m)
        if not matmul_dims(node).fits_steps(step) or (step % POOL_SELECTOR_ROWS and POOL_SELECTOR_ROWS % step):
            raise ConfigRefused(
                f'{node.name}: its fused pool sums whole kernel steps of one run, {POOL_SELECTOR_ROWS} rows at a '
                f'time, but a run holds {matmul_dims(node).pooled_rows} rows and a step {step}.'
            )

    def kernel_params(self, node, config):
        dims = matmul_dims(node)
        pool = DensePoolConfig(
            rows=dims.pooled_rows,
            groups=dims.outer * dims.rows // dims.pooled_rows,
            extent=int(config.io_views[node.outputs[0].name].compacted_full_outer),
            shift=_pool_shift(node),
        )
        return {**super().kernel_params(node, config), 'pool': pool}


@register_variant
class DenseRowWiseOpImplVariant(_DenseVariantBase):
    """Dense with the rows partitioned across cascade chains ('outer' contract)."""

    variant_id = 'dense.b.r.row.v1'
    contract = 'outer'
    plevel = 10

    def kernel_outer_extent(self, lhs_view):
        return lhs_view.compacted_tile_outer

    def describe_input_staging(self, _node, config, tensor_name, port):
        return describe_outer_lhs_staging(config.io_views[tensor_name], config.parallelism, port)

    def describe_output_staging(self, _node, config, tensor_name, port):
        return describe_outer_output_staging(config.io_views[tensor_name], port)

    def pack(self, inst: ExecutionInstance) -> Dict[str, Any]:
        # The packers slice columns as chain*N_slice; here N_slice is the whole N, so pack a
        # single chain (offset 0, full width) and give every row-group that same copy.
        p = inst.config
        W, b, n_in, n_out = self._quantize_weight_bias(inst)
        lhs_view = p.io_views[inst.node.inputs[0].name]
        output_view = p.io_views[inst.node.outputs[0].name]
        cas_num = int(p.parallelism.cas_num)

        packed_W = pack_mmul_rhs_matrix(
            W,
            K=n_in,
            N=n_out,
            K_slice=lhs_view.tile_inner,
            N_slice=output_view.tile_inner,
            microtile_k=p.microtiling.microtile_k,
            microtile_n=p.microtiling.microtile_n,
            cas_length=p.parallelism.cas_length,
            cas_num=1,
            dtype=np_dtype_for_spec(p.precision['rhs']),
        )
        packed_W = np.repeat(packed_W, cas_num, axis=0)

        packed_B = None
        if b is not None:
            packed_B = pack_vector_by_n_slice(
                b,
                N=n_out,
                N_slice=output_view.tile_inner,
                cas_num=1,
                dtype=np_bias_dtype_for_spec(p.precision['bias']),
            )
            packed_B = np.repeat(packed_B, cas_num, axis=0)
        return {'packed_weights': packed_W, 'packed_bias': packed_B}


class _ResidualDenseMixin:
    """A Dense fused with the Add of a residual (dense_residual.cpp, dense_residual_graph.h): each chain's last
    kernel reads the residual's share of its output on `in2`, staged as that output leaves, in its own tile's
    `PING_PONG_BANKS` crossed with the buffers there, and adds it to its rows as add.v1 adds them."""

    supported_fusions = _DenseVariantBase.supported_fusions | {'residual'}
    graph_header = 'dense_residual_graph.h'
    graph_name = 'dense_residual_graph'

    def matches(self, node: OpNode, device, directives) -> bool:
        return super().matches(node, device, directives) and 'fused_residual' in node.attributes

    def resolve(self, node: OpNode, device, directives, input_contracts) -> DenseConfig:
        config = super().resolve(node, device, directives, input_contracts)
        if config.row_blocks == 1:
            raise ConfigRefused(f'{node.name}: a residual adds to two or four row microtiles a step, not one.')
        residual = input_tensor_for_role(node, 'residual')
        precision = {
            **config.precision,
            'rows': resolve_exact_storage_dtype(
                node.attributes['fused_residual'].input_precision, namespace='rows', layer_name=node.name
            ),
            'residual': resolve_exact_storage_dtype(residual.precision, namespace='residual', layer_name=node.name),
        }
        output = config.io_views[node.outputs[0].name]
        return dataclasses.replace(config, precision=precision, io_views={**config.io_views, residual.name: output})

    def validate_config(self, node: OpNode, config: DenseConfig, device) -> None:
        """A residual buffer and the output's (or, where a kernel reads its input in its own tile, the input's) fit one
        bank together."""
        super().validate_config(node, config, device)
        _residual_config(node, config)
        lhs_view = config.io_views[input_tensor_for_role(node, 'lhs').name]
        rows, n = self.kernel_outer_extent(lhs_view), int(config.io_views[node.outputs[0].name].tile_inner)
        tile = rows * n * element_bytes(config.precision['residual'])
        beside = rows * max(
            n * element_bytes(config.precision['output']),
            int(lhs_view.tile_inner) * element_bytes(config.precision['lhs']),
        )
        if tile + beside > int(config.bank_mem_bytes):
            raise ConfigRefused(
                f'{node.name}: its residual tile of {tile} bytes and the {beside} bytes beside it overflow a bank.'
            )

    def kernel_params(self, node, config):
        return {**super().kernel_params(node, config), 'residual': _residual_config(node, config)}

    def describe_input_staging(self, node, config, tensor_name, port):
        if tensor_name != input_tensor_for_role(node, 'residual').name:
            return super().describe_input_staging(node, config, tensor_name, port)
        staging = self.describe_output_staging(node, config, node.outputs[0].name, port)
        return dataclasses.replace(staging, access='read', boundary_dimension=staging.io_boundary_dimension)

    def buffer_locations(self, node, config, anchor_row):
        last = [
            (port, row, kernel) for group, port, row, kernel, _ in cascade_ports(config, anchor_row) if group == 'out1'
        ]
        residual = tuple(
            BufferLocation('in2', port, kernel, row, PING_PONG_BANKS[::-1], (kernel, row)) for port, row, kernel in last
        )
        return (*super().buffer_locations(node, config, anchor_row), *residual)

    def build_ports(self, node: OpNode, config: DenseConfig):
        ports = super().build_ports(node, config)
        length, chains = int(config.parallelism.cas_length), int(config.parallelism.cas_num)
        endpoints = tuple((f'kk[{chain * length + length - 1}].in[3]',) for chain in range(chains))
        residual = input_tensor_for_role(node, 'residual').name
        inputs = {**ports.inputs, residual: PortBinding('in2', chains, PORT_KIND_BUFFER, endpoints)}
        return PortMap(inputs=inputs, outputs=ports.outputs)


@register_variant
class DenseResidualOpImplVariant(_ResidualDenseMixin, DenseOpImplVariant):
    variant_id = 'dense.b.r.residual.v1'


@register_variant
class DenseRowWiseResidualOpImplVariant(_ResidualDenseMixin, DenseRowWiseOpImplVariant):
    variant_id = 'dense.b.r.row.residual.v1'


def _residual_config(node, config: DenseConfig) -> DenseResidualConfig:
    """The fused Add's arithmetic, as add.v1 resolves it: the coarser of the rows and the residual shifted onto the
    finer one's fixed point, where their sum is exact, then converted to the output's."""
    rows, residual = config.precision['rows'], config.precision['residual']
    fracs = (int(rows.frac), int(residual.frac), int(config.precision['output'].frac))
    width = max(int(rows.width), int(residual.width))
    return DenseResidualConfig(*aligned_sum_shifts(node.name, fracs, width, config.accumulator_tag))


def _pool_shift(node) -> int:
    """The right shift converting a run's sum of row codes into its output row's codes: log2(rows) for an average, and
    the two lanes' fraction bits apart. The rows round into their own lane first, as the model quantizes them before
    the pool; refused by name where 8-bit codes cannot compute the pool exactly."""
    pool, rows = node.attributes['fused_pool'], matmul_dims(node).pooled_rows
    kind, row, out = pool.kind, pool.input_precision, node.outputs[0].precision
    for name, lane in (('rows', row), ('pooled rows', out)):
        if not isinstance(lane, QuantIntent) or int(lane.width) != 8:
            raise NotImplementedError(
                f'{node.name}: its fused {kind} pool sums 8-bit codes, but its {name} are {lane}.'
            )
    if (row.signed, row.rounding, row.saturation) != (out.signed, out.rounding, out.saturation):
        raise NotImplementedError(
            f'{node.name}: its rows ({row}) and pooled rows ({out}) differ in sign, rounding or saturation; its fused '
            'pool writes codes of one kind.'
        )
    if kind == 'average' and rows & (rows - 1):
        raise NotImplementedError(
            f'{node.name}: an average of {rows} rows divides by {rows}, which is no power of two; a sum pool, the '
            f'1/{rows} folded into the next layer, takes any count.'
        )
    shift = (rows.bit_length() - 1 if kind == 'average' else 0) + int(row.frac) - int(out.frac)
    if shift < 0:
        raise NotImplementedError(
            f'{node.name}: its pooled rows have {int(out.frac)} fraction bits, more than the {kind} of codes with '
            f'{int(row.frac)} holds; give them at most {int(out.frac) + shift}.'
        )
    return shift


def _check_stream_rows(node, config: DenseConfig, axes) -> None:
    """The stream kernels read the LHS untransposed and move a stream in 128-bit chunks, re-tiling a row band in
    registers: a microtile row of each streamed operand must be whole chunks, or half a chunk zipped from an even
    number of rows."""
    if config.flags.transpose_lhs:
        raise ConfigRefused(f'{node.name}: the stream kernels read the LHS in row order; they cannot transpose it.')
    m = int(config.microtiling.microtile_m)
    for axis, extent, spec in axes:
        row_bytes = int(extent) * element_bytes(spec)
        if row_bytes == 8 and m % 2 == 0:
            continue
        if row_bytes >= 16 and row_bytes % 16 == 0:
            continue
        raise ConfigRefused(
            f'{node.name}: microtile {axis}={extent} of {element_bytes(spec)}-byte elements ({row_bytes} B '
            f'per row, M={m}) cannot be staged from a stream; a row must be a multiple of 16 B, '
            'or 8 B with an even M.'
        )


# the stream kernels' stack (dense_bias_relu_graph.h) and ADF's system data beside it, as STACK_BANK_RESERVED_BYTES
# counts beside a 1 KB stack
STREAM_STACK_BYTES = 2048 + STACK_BANK_RESERVED_BYTES - 1024


def _check_stream_bank(node, config: DenseConfig, stream_in: bool, stream_out: bool) -> None:
    """A stream kernel keeps its bands in static arrays (dense_bias_relu_stream.cpp), in its stack's bank beside the
    stack, ADF's system data and, in a chain's first kernel, the bias: a streamed LHS's two raw bands and its re-tiled
    one, an emitted output's two bands (measured: AIE1's 4 KB of output bands at N=512 fail the mapper)."""
    band = 2 * int(config.microtiling.microtile_m)
    k = int(config.io_views[input_tensor_for_role(node, 'lhs').name].tile_inner)
    n = int(config.io_views[node.outputs[0].name].tile_inner)
    lhs = 3 * band * k * element_bytes(config.precision['lhs']) if stream_in else 0
    out = 2 * band * n * element_bytes(config.precision['output']) if stream_out else 0
    bias = n * element_bytes(config.precision['bias'])
    # every kernel streams the LHS in; a chain's first holds the bias, its last the output bands
    most = lhs + (max(bias, out) if int(config.parallelism.cas_length) > 1 else bias + out)
    if STREAM_STACK_BYTES + most > int(config.bank_mem_bytes):
        raise ConfigRefused(
            f'{node.name}: its stream bands and bias ({most} bytes) and its stack overflow the {config.bank_mem_bytes}'
            '-byte bank they share; split its features over more tiles.'
        )


class _StreamBankMixin:
    """Dense with a stream end, whose kernels' bands share their stack's bank (`_check_stream_bank`)."""

    def validate_config(self, node: OpNode, config: DenseConfig, device) -> None:
        super().validate_config(node, config, device)
        _check_stream_bank(
            node, config, self.input_port_kind == PORT_KIND_STREAM, self.output_port_kind == PORT_KIND_STREAM
        )


def _stream_locations(config, anchor_row, group: str) -> tuple:
    return tuple(
        StreamLocation(g, p, col, row) for g, p, row, col, _ in cascade_ports(config, anchor_row) if g == group
    )


class _StreamInputDenseMixin(_StreamBankMixin):
    """Dense whose LHS arrives on a core stream in row order, re-tiled in registers instead of by a DMA."""

    input_port_kind: ClassVar[str] = PORT_KIND_STREAM

    def buffer_locations(self, node, config, anchor_row):
        return tuple(loc for loc in super().buffer_locations(node, config, anchor_row) if loc.port_group != 'in1')

    def stream_locations(self, node, config, anchor_row):
        return super().stream_locations(node, config, anchor_row) + _stream_locations(config, anchor_row, 'in1')

    def describe_input_staging(self, _node, config, tensor_name, port):
        return describe_stream_staging(
            config.io_views[tensor_name], port, 'read', self.contract, config.parallelism.cas_length
        )

    def validate_config(self, node: OpNode, config: DenseConfig, device) -> None:
        super().validate_config(node, config, device)
        _check_stream_rows(node, config, [('K', config.microtiling.microtile_k, config.precision['lhs'])])


class _StreamOutputDenseMixin(_StreamBankMixin):
    """Dense whose output leaves on a core stream in row order, emitted band by band as it is computed."""

    output_port_kind: ClassVar[str] = PORT_KIND_STREAM

    def buffer_locations(self, node, config, anchor_row):
        return tuple(loc for loc in super().buffer_locations(node, config, anchor_row) if loc.port_group != 'out1')

    def stream_locations(self, node, config, anchor_row):
        return super().stream_locations(node, config, anchor_row) + _stream_locations(config, anchor_row, 'out1')

    def describe_output_staging(self, _node, config, tensor_name, port):
        return describe_stream_staging(config.io_views[tensor_name], port, 'write', self.contract)

    def validate_config(self, node: OpNode, config: DenseConfig, device) -> None:
        super().validate_config(node, config, device)
        _check_stream_rows(node, config, [('N', config.microtiling.microtile_n, config.precision['output'])])


class _StreamDenseMixin(_StreamInputDenseMixin, _StreamOutputDenseMixin):
    """Stream-port flavour of a dense variant."""


@register_variant
class DenseStreamOpImplVariant(_StreamDenseMixin, DenseOpImplVariant):
    variant_id = 'dense.b.r.stream.v1'


@register_variant
class DenseRowWiseStreamOpImplVariant(_StreamDenseMixin, DenseRowWiseOpImplVariant):
    variant_id = 'dense.b.r.row.stream.v1'


@register_variant
class DenseStreamInputOpImplVariant(_StreamInputDenseMixin, DenseOpImplVariant):
    variant_id = 'dense.b.r.stream_in.v1'


@register_variant
class DenseRowWiseStreamInputOpImplVariant(_StreamInputDenseMixin, DenseRowWiseOpImplVariant):
    variant_id = 'dense.b.r.row.stream_in.v1'


@register_variant
class DenseStreamOutputOpImplVariant(_StreamOutputDenseMixin, DenseOpImplVariant):
    variant_id = 'dense.b.r.stream_out.v1'


@register_variant
class DenseRowWiseStreamOutputOpImplVariant(_StreamOutputDenseMixin, DenseRowWiseOpImplVariant):
    variant_id = 'dense.b.r.row.stream_out.v1'
