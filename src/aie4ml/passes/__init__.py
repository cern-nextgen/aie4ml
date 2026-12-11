"""Optimizer passes specific to the AIE backend."""

from .base import AIEPass, run_aie_passes
from .choose_parallelism import ChooseParallelism
from .fold_apply_alpha import FoldApplyAlpha
from .fold_bias import FoldBias
from .fold_scale import FoldScale
from .fold_views import FoldViewOps
from .fuse_attention import FuseAttention, absorb_projections
from .fuse_ops import FuseOps, fuse_residuals
from .pack import PackKernelArtifacts
from .placement import PlaceKernels
from .resolve import Resolve
from .time_design import TimeDesign
from .transport import (
    ClassifyTransportEntries,
    CollectMemoryEntries,
    CompactBufferRank,
    ContiguousMemtileTiles,
    LegalizeFanoutEntries,
    LegalizeMemtilePortLimits,
    MaterializeMemoryPlan,
    PlaceStreamEnds,
)
from .verify_physical import VerifyPhysicalPlan

__all__ = [
    'ChooseParallelism',
    'AIEPass',
    'run_aie_passes',
    'FuseAttention',
    'absorb_projections',
    'fuse_residuals',
    'FuseOps',
    'FoldApplyAlpha',
    'FoldBias',
    'FoldScale',
    'FoldViewOps',
    'CompactBufferRank',
    'ContiguousMemtileTiles',
    'LegalizeFanoutEntries',
    'LegalizeMemtilePortLimits',
    'Resolve',
    'TimeDesign',
    'VerifyPhysicalPlan',
    'PackKernelArtifacts',
    'PlaceKernels',
    'CollectMemoryEntries',
    'ClassifyTransportEntries',
    'MaterializeMemoryPlan',
    'PlaceStreamEnds',
]
