# Copyright 2025 D. Danopoulos, aie4ml
# SPDX-License-Identifier: Apache-2.0

"""hls4ml-specific utilities: precision bridge and parameter tensor creation."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional

import numpy as np
from hls4ml.model.types import FixedPrecisionType, IntegerPrecisionType, PrecisionType

from ...aie_types import QuantIntent, RoundingMode, SaturationMode
from ...ir import LogicalIR, TensorVar
from ..common import normalize_directives


def _to_quant_intent(precision: PrecisionType, name: str) -> QuantIntent:
    """The fixed-point precision of `name`; any other is refused: float models go through the ONNX frontend."""
    if not isinstance(precision, (FixedPrecisionType, IntegerPrecisionType)):
        raise ValueError(
            f'{name}: hls4ml precision {precision} is not fixed-point. The hls4ml frontend takes quantized models; '
            'convert a float model through the ONNX frontend.'
        )
    return QuantIntent(
        width=int(precision.width),
        frac=int(precision.fractional),
        signed=bool(precision.signed),
        rounding=RoundingMode[precision.rounding_mode.name],
        saturation=SaturationMode[precision.saturation_mode.name],
    )


def _precision_of(var) -> Optional[QuantIntent]:
    precision = getattr(getattr(var, 'type', None), 'precision', None)
    return None if precision is None else _to_quant_intent(precision, var.name)


def _get_post_activation_precision(layer, model) -> Optional[QuantIntent]:
    """Recover Dense output precision when hls4ml's eliminate_linear_activation removed the
    trailing QActivation before lowering, leaving the output_var at accumulator precision.
    """
    config = model.config
    lnp = getattr(config, 'layer_name_precision', {})
    linear_key = f'{layer.name.lower()}_linear_result'
    if linear_key not in lnp:
        return None

    existing_names = {lr.name.lower() for lr in model.get_layers()}
    keys = list(lnp.keys())
    try:
        start = keys.index(linear_key)
    except ValueError:
        return None

    for key in keys[start + 1 :]:
        if not key.endswith('_result'):
            continue
        val = lnp[key]
        if val == 'auto':
            continue
        candidate_name = key[: -len('_result')]
        if candidate_name in existing_names:
            return None
        return _to_quant_intent(config.backend.convert_precision_string(val), key)
    return None


def extract_layer_directives(layer, model) -> Dict[str, Any]:
    """Compiler directives for one layer from the hls4ml config; flat keys win over the nested dicts."""
    cfg = model.config.get_layer_config_value
    raw: Dict[str, Any] = {}
    for key in ('placement', 'microtiling', 'parallelism', 'io_route', 'layout', 'ports', 'input_fold'):
        value = cfg(layer, key)
        if value is not None:
            raw[key] = value
    for section, keys in (
        ('microtiling', ('microtile_m', 'microtile_k', 'microtile_n')),
        ('parallelism', ('cas_num', 'cas_length', 'contract')),
    ):
        flat = {key: cfg(layer, key) for key in keys if cfg(layer, key) is not None}
        if flat:
            raw[section] = {**dict(raw.get(section) or {}), **flat}
    return normalize_directives(layer.name, raw)


# TODO: _create_weight_tensors works around hls4ml's ReplaceMultidimensionalDenseWithConv,
# which creates PointwiseConv1D nodes without propagating weight_quantizer or pre-quantized
# data. Fix: either patch multi_dense.py (a) or keep carrying data here (b, current).


def _create_weight_tensors(layer, graph: LogicalIR):
    """Create weight and bias TensorVars for a weighted layer and register them in the graph.

    Returns (weight_tv, bias_tv); bias_tv is None if the layer has no bias.
    """
    weight_var = layer.weights.get('weight')
    if weight_var is None:
        raise RuntimeError(f'Layer {layer.name}: Dense node has no weight variable.')
    weight_precision = getattr(weight_var.type, 'precision', None)
    if weight_precision is None:
        raise RuntimeError(f'Layer {layer.name}: weight has no precision metadata.')

    # Dense: hls4ml pre-quantizes weights; Conv1D (from multi_dense): raw floats, need RND_CONV.
    hls_pre_quantized = layer.get_attr('weight_quantizer') is not None
    raw_intent = _to_quant_intent(weight_precision, f'{layer.name}_weight')
    if hls_pre_quantized:
        weight_data, weight_intent = weight_var.data, raw_intent
    else:
        weight_data = getattr(weight_var, 'data_unquantized', weight_var.data)
        weight_intent = replace(raw_intent, rounding=RoundingMode.RND_CONV)

    weight_tv = TensorVar(
        name=f'{layer.name}_weight',
        shape=np.asarray(weight_data).shape,
        precision=weight_intent,
        data=weight_data,
    )
    graph.add_tensor(weight_tv)

    if layer.get_attr('bias_data') is None:
        return weight_tv, None
    bias_var = layer.weights.get('bias')
    if bias_var is None or bias_var.data is None:
        raise RuntimeError(f'Layer {layer.name}: has bias data but no bias weight.')

    bias_precision = getattr(bias_var.type, 'precision', None)
    if bias_precision is None:
        raise RuntimeError(f'Layer {layer.name}: bias has no precision metadata.')
    bias_intent = _to_quant_intent(bias_precision, f'{layer.name}_bias')

    if hls_pre_quantized:
        bias_data = bias_var.data
    else:
        # Pre-quantize raw bias with QKeras-compatible rounding so pack re-quantization is idempotent.
        raw_bias = getattr(bias_var, 'data_unquantized', bias_var.data)
        delta = 2.0 ** -int(bias_intent.frac)
        bias_data = np.round(np.asarray(raw_bias, dtype=np.float64) / delta) * delta

    bias_tv = TensorVar(
        name=f'{layer.name}_bias',
        shape=np.asarray(bias_data).shape,
        precision=bias_intent,
        data=bias_data,
    )
    graph.add_tensor(bias_tv)
    return weight_tv, bias_tv


def assert_true_pointwise(layer) -> None:
    """A Conv1D that stands in for a Dense must really be pointwise; hls4ml's multi-dense
    replacement only ever produces that shape."""
    filt_w = layer.get_attr('filt_width')
    stride_w = layer.get_attr('stride_width')
    pad_l = layer.get_attr('pad_left')
    pad_r = layer.get_attr('pad_right')
    if not (filt_w == 1 and stride_w == 1 and pad_l == 0 and pad_r == 0):
        raise ValueError(f'{layer.name}: PointwiseConv1D is not true pointwise.')
    if layer.get_attr('in_width') != layer.get_attr('out_width'):
        raise ValueError(f'{layer.name}: PointwiseConv1D is not true pointwise.')


def is_pointwise_dense(layer) -> bool:
    """Whether a convolution layer is a Dense in disguise: a 1x1 window over every pixel.

    A Conv2D that is not pointwise is an ordinary convolution and lowers to the conv2d family.
    """
    if layer.class_name == 'Conv1D':
        assert_true_pointwise(layer)
        return True
    if layer.class_name != 'Conv2D':
        return False
    return (
        (layer.get_attr('filt_height'), layer.get_attr('filt_width')) == (1, 1)
        and (layer.get_attr('stride_height'), layer.get_attr('stride_width')) == (1, 1)
        and not any(layer.get_attr(f'pad_{side}', 0) for side in ('top', 'bottom', 'left', 'right'))
        and (layer.get_attr('in_height'), layer.get_attr('in_width'))
        == (layer.get_attr('out_height'), layer.get_attr('out_width'))
    )
