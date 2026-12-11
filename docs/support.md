# Support Reference

The [README](../README.md) lists what each generation supports. This page gives the details that matter when a model
is close to a limit: what each operator accepts, how it can be split across tiles, and what conversion refuses.
Anything outside these limits fails during conversion with a message naming the layer and the reason; nothing falls
back silently.

Quantization is static and per tensor. Scales are powers of two, so rescaling is a shift.

## Parallelism

Each compute kernel that is not fused (Dense/MatMul, Conv2D, etc.) can span several AI Engine tiles. The compiler
chooses every layer's split for the whole model at once, keeping the hand-overs between layers direct where it can and
falling back to a memory tile where it must, or where a skip connection waits on two or more kernels (a direct
hand-over holds two frames, a memory tile two more) (`AIEConfig`):

- `Optimize: 'resource'` (default) uses the fewest tiles that fit, then the fewest memory-tile hand-overs, then the
  lowest latency.
- `Optimize: 'throughput'` takes the lowest interval (the highest throughput), then the lowest latency (each within
  10%, which the estimate cannot tell apart), then the fewest memory-tile hand-overs and tiles, within `MaxTiles`
  (default: the whole array). `'performance'`, its former name, still selects it.
- `Optimize: 'latency'` takes the lowest latency (first inference), then the lowest interval, likewise.

`'latency'` and `'throughput'` then trade: over the fastest design found, the search takes one whose latency is at
most 5% higher where its interval is at least 5% lower and saves at least twice the share of latency it spends (in
`'throughput'`, the two swapped), the one saving most for what it spends. It weighs the designs it placed already and
builds more only within `SearchBuilds`. The lowering prints the trade it made; `Tradeoff: False` keeps the fastest.

All rank designs by their estimated cycles. Every generation ships a cost model calibrated against the AIE compiler
and simulator (`aie4ml-calibrate`): each kernel's cycles from its compiled loops, a chain's from its cascade accesses,
each hand-over's from its bytes and the setups fitted on that generation, composed over the placed design inference by
inference. A kernel it does not cover (a variant not calibrated, Conv2D among them, a shape outside the fit, a kernel
source changed since) takes the analytic estimate, its multiply-accumulates or loads, which only ranks: the lowering
names those layers, and `aie_pipeline.json` (`timing.analytic`) says why.

`aie4ml-calibrate --target <part or platform> --variant <ids>` fits a generation's cost model where Vitis is installed:
it compiles and simulates kernels of each variant, resuming from what its work directory measured before, and writes
the artifact into the package (`aie4ml/cost/artifacts`). A cost model holds for the AIE compiler it was calibrated
with; another warns at lowering.

Placement keeps a hand-over in one shared buffer where the consumer's core reaches the producer's memory (west, north
or south; east on AIE odd rows), and decides which hand-overs to share: it solves the whole placement at once
(OR-Tools CP-SAT), every stream within the switches' ports, ranked like the designs (`Optimize`): latency, interval
and the hand-overs a DMA copies, then the layout. Each solve takes up to `PlacerTime` (default 400) of the solver's
deterministic time units (about a second of one worker's search each), and as many seconds at most; a rerun may return
another placement ranking alike. Each memory-tile buffer then takes a memory tile of its own beside the tiles it
streams to and from, and each PLIO a column with a PL interface, at most two in and three out a column; all are placed
at once with a route for each of their streams within the switches' ports, and pinned. Where no placement fits, the
design is refused and the search builds the next; one whose ops' tiles and buffers cannot even pack in the array is
refused before the solver runs, as a check refuses one (below).

The search builds designs in the order of their best case -- every hand-over some placement can share taken as shared
-- until none left can beat the best placed one, which then is the best there is (`proven`). Whether hand-overs some
placement shares each can all be shared at once only placement tells, so on a crowded array many designs may rank
better than they place: at most `SearchBuilds` designs are built (default 4), and the best of them is kept, not proven
the best. A design a later check refuses once built takes none of those builds, but at most `SearchRefusals` (default
64) are refused before the search stops the same way. A design placement finds no placement for within its time is
cut as one it cannot place, and the design kept is then not proven the best. A rewrite that pays only in some designs
(an attention head absorbing its projections, a residual sum fused into its Dense) is searched with and without, in
every combination, the designs of every graph built in this one order, each graph within its own builds.

`Effort` (`'quick'`, `'default'`, `'thorough'`) sets these budgets at once, `SearchTime` among them, the deterministic
time of each of the search's own solves; a budget named beside it overrides it (hls4ml: `effort=`). The search prints
each design it bounds, builds or refuses as it goes, with the seconds it has taken.

| `Effort` | `SearchTime` | `SearchBuilds` | `SearchRefusals` | `PlacerTime` |
|---|---|---|---|---|
| `'quick'` | 75 | 2 | 16 | 100 |
| `'default'` | 300 | 4 | 64 | 400 |
| `'thorough'` | 1200 | 16 | 256 | 1600 |

`AIEConfig` takes these options, `Iterations` and the PL ones ([PL integration](README_PL_integration.md)), beside the
device's facts (`aie_devices.json`), which a key of the same name overrides; any other key is an error
(`aie4ml.aie_config`).

A layer's split can be fixed per layer (`LayerDirectives` in the ONNX config, or the hls4ml layer config); the
compiler keeps what is given and chooses the rest:

- `parallelism: {cas_length: L}` splits the reduction (input features or channels) over a chain of `L` tiles.
- `parallelism: {cas_num: C}` runs `C` chains side by side, each computing a share of the output features or
  channels (`contract: 'inner'`) or of the rows (`contract: 'outer'`).
- `ports: 'stream'`(exp) moves a Dense or a Conv2D over streams instead of memory buffers; a Dense also takes one
  side alone (`ports: {inputs: 'stream'}` or `{outputs: 'stream'}`).

The choice is in the project's `aie_pipeline.json` (`optimizer`) and the `aie4ml.report` summary.
`aie4ml.design_directives(aie_pipeline_json, directives)` adds it to `directives` with every layer's place: lowering
the same model with them builds that design again, place for place.

## Dense and MatMul

- **Formats** (inputs × weights): int8 × int8, int16 × int8 and float32 × float32 on every generation; int16 × int16
  and bfloat16 on AIE-ML and AIE-MLv2; FP8 E4M3 on AIE-MLv2. int8 × int16 is refused on every generation.
- **Dense** has constant weights, an optional bias and a fused ReLU. **MatMul** multiplies two activations; its
  right operand is 2-D and may be broadcast across the left operand's leading axes. A batched right operand is refused.
- **Residual sum**: an Add of a quantized Dense's output, read nowhere else, and another tensor of its shape may fuse
  into the Dense, which rounds its rows as the Add read them and adds the residual in its last kernel, exactly as the
  Add would; the design search keeps it fused where that design is better. The Add stays where it applies a ReLU,
  either operand is read through a view, or the sum rounds otherwise than the rows.
- **Transposed operands**: an activation operand read through a Transpose of its last two axes (a Dense or MatMul
  input, a MatMul's right operand such as Kᵀ in Q·Kᵀ) is read as its producer stores it, a microtile at a time, and
  transposed in registers. It hands over without a memory tile where the producer writes the consumer's microtiles
  (8×8 ones: AIE-MLv2's, and AIE-ML's where the design uses 8-row microtiles); otherwise a memory tile re-tiles it.
  AIE1 refuses it: its cores transpose 8- and 16-bit values at scalar speed.
- **Parallelism**: `cas_length` splits the reduction over a cascade chain; `cas_num` runs parallel chains over the
  output features (`contract: 'inner'`) or the rows (`'outer'`). What a directive leaves open, the compiler chooses for
  the whole model (`AIEConfig.Optimize`: `'resource'`, `'throughput'` or `'latency'`, see Parallelism above).
- **Microtile**: each generation has a default mmul shape per format. `microtiling: {microtile_m, microtile_k,
  microtile_n}` picks another shape the generation supports; the error lists the allowed ones.
- **One sample**: a Dense whose rows fit one microtile row block (batch 1) runs a kernel that computes one row
  block instead of two, on the fewest-row microtile a following Dense reads directly (2 rows on AIE1 and AIE-ML, 4
  on AIE-MLv2), or on its producer's microtile where the generation offers it.
- **Ports**: buffers by default; `ports: 'stream'` moves each tile's padded block over core streams, for any split.
  A stream end on one side only, the other a buffer, lets a Dense at the graph boundary take its input or emit its
  output in row order without DMA descriptors (AIE1 inputs wider than 8 bytes a row, or long sequences); a stream
  costs core cycles at 32 bits per cycle, so buffers stay faster where they fit.
- **Batch**: the leading axis of the model's input (ONNX: its input shape; hls4ml: `batch_size`, default 1). Its
  rows are padded to whole microtiles; the host pads the input and trims the output.
- **Pooling over sets**: a ReduceMean or ReduceSum over the axes between the first and the last -- `(G, T, C)` over
  `T`, or a Reshape `(G*T, C) -> (G, T, C)` of 2-D rows -- runs in the int8 Dense producing the rows, which writes one
  row per group. It rounds each row into its 8-bit lane, sums a group's codes and converts the sum once into the
  pooled lane, as the model's QuantizeLinear does: an average needs `T` a power of two, and both lanes the same sign,
  rounding and saturation. Each group is whole kernel steps (4 to 32 rows); the Dense splits K and N only, on buffer
  ports.

## Conv2D

- **Formats**: int8 activations × int8 weights on every generation. On AIE-ML and AIE-MLv2, activations may also be
  int16, in and out, so int16 and int8 layers can follow each other.
- **Window**: any kernel shape (validated up to 7×7), asymmetric zero padding smaller than the kernel, `groups`
  including depthwise, any stride, batch 1. Dilation is refused. An int16 input needs a horizontal stride of 1.
- **Fused into the conv**: bias, ReLU, a following 2×2 stride-2 MaxPool (ReLU on either side of it), and a Flatten
  into a Dense, which reads the conv's output directly. Split over output-channel chains, each chain flattens its
  own channels and the Dense orders its weight rows to match: a Dense with one cascade stage per chain reads each
  chain's slice directly, and any other split goes through a memory tile. Such a flattened output cannot be a graph
  output.
- **Layout**: channels-last, in blocks of 8 channels. A channel count that is not a multiple of 8 is padded with zeros.
- **Parallelism**: `cas_length` splits the input channels over a cascade and `cas_num` splits the output channels
  (`'inner'`) or the output rows (`'outer'`); every split must be whole 8-channel blocks or equal row bands. A row
  band whose window reads its neighbours' rows takes them from the graph input or, behind a conv split into the same
  bands, from the neighbouring bands themselves, one tile per band: that needs stride 1, a window that keeps or
  shrinks the height (same or valid padding), equal bands of its output too, and a halo no deeper than the band
  beside it. With a fused pool, each row band must hold whole pool windows.
- **Depthwise** (one channel per group): on AIE-ML and AIE-MLv2, an int8 layer with a horizontal stride of 1 and no
  fused pool or flatten runs a channelwise kernel, on one tile or split by rows. Otherwise, and on AIE1, it runs the
  general kernel on block-diagonal weights.
- **Memory**: each tile's input, output and weights must each fit one memory bank (8 KB on AIE1, 16 KB on AIE-ML
  and AIE-MLv2). The compiler splits a layer that does not fit; held by a directive to a split that does not, the
  conversion stops and says why.
- **Stride > 1**: runs on buffer ports. A small retiler kernel on the neighbouring tile regroups the input columns,
  which costs one extra tile and one pipeline stage of latency. A row-only stride needs no retiler. A strided conv
  split by rows must read from the graph input.
- **Few input channels**: an int8 conv reading the graph input with at most 4 channels on buffer ports, one group,
  folds its input: a small kernel on the neighbouring tile gives each output pixel its whole window, its channels
  padded to 1, 2 or 4 (2 or 4 on AIE1), and the conv runs a 1×1 over it, filling its 8-channel blocks with the window
  instead of zeros.
  The horizontal stride goes with it (a power of two up to 8 over the padded channels: 2 for 3 or 4 channels), so it
  needs no retiler. It costs one extra tile and one pipeline stage of latency. Where one tile's folded frame outgrows
  a memory bank, the conv reads its input unfolded: on AIE1, a 16×16 image of 3 channels folds once split into rows.
  `input_fold: False` reads it unfolded anyway, as the design search does where the extra tile does not pay.
- **Graph boundary**: a buffer port carries one 8-channel block, so an input or output with more channels at the
  boundary needs a matching `cas_length` or `cas_num`, or stream ports.
- **Streams** (`ports: 'stream'`): one tile, int8, stride 1, no pool or flatten. They let a frame of several channel
  blocks cross the boundary through one port, at roughly two to four times the cycles of buffer ports.

## Add

Two inputs and the output of the same shape and storage type; no broadcasting. The inputs may be quantized apart (a
residual sum): the coarser is shifted to the finer's fixed point, so the sum is exact. Parallel chains split the rows
or the features (`cas_num`); there is no cascade. A residual sum of a Dense's output may fuse into the Dense (see
Dense).

## LayerNorm

int8 in and out, over the last axis, whose length must be a power of two, with constant gamma and beta and a
positive epsilon. `cas_num` splits the rows. The tiled layout (the default) is within one code of float LayerNorm;
the linear layout rounds the mean to a whole code and needs |beta| < 1.

## Softmax

int8 in, uint8 (Q8) or int16 (Q15) out, over the last axis, whose length must be a multiple of 8 (32 with
`layout: 'linear'`). The default computes the exponential accurately (beta): the tiled layout on AIE-ML and
AIE-MLv2 works in bf16 inside, within one code of float softmax for uint8 output and about 0.2% for int16; the
linear layout and AIE1 use integer arithmetic and emit uint8 only. `approximation` selects a faster surrogate (HCCS),
accurate only for a model trained with it (QAT).
`cas_num` splits the rows.

HCCS takes the trained `B`, `S` and `Dmax` (one set per Softmax) and scores each element `B - S*min(max - x, Dmax)` on
the raw int8 codes, so a constant scale before the Softmax (such as `1/sqrt(d)`) must be trained into them. For an axis
of length `n`: `0 <= S, Dmax <= 127`, `S*Dmax <= B` (a zero floor is allowed), `B + (n-1)*(B - S*Dmax) >= 256` and
`n*B <= 32767`. `use_clb: true` normalises by a power of two instead of an exact division, several times faster; use
it when the model was trained that way. `inv_shift` (default 15) must be 14 or 15 with `use_clb` and uint8 output.

## Attention

A head's `Q·Kᵀ` (K read transposed) -> Softmax -> `·V` fuses into one op on AIE-ML and AIE-MLv2: int8 Q, K, V,
int8 logits or, as exporters leave them, unquantized ones (a constant scale such as `1/sqrt(d)` folds in), uint8
(Q8) probabilities, int8 out, up to 128 tokens, head dimension a multiple of 8. The Softmax's name, its `parallelism`
and its `placement` direct it: `cas_num` splits the queries, `cas_length` 2 gives the values and the division a second
tile. A Softmax with any other directive, or a directed matmul, keeps the three ops. Where Q, K and V are Dense
projections of one int8 x (with a bias at most, none directed), the design search also weighs fusing them in: each
chain then projects the keys, the values and its queries itself, so no Dense tiles or hand-overs come before the
attention. An Add of an int8 or int16 bias U to the logits before the Softmax (an attention mask or a relative-position
bias) fuses in too, where U is no finer than the products and the logits' scale a power of two (head
dimensions 16 and 64 as exporters scale them); each chain reads its queries' rows of U. In a multi-head graph U is
every head's (2D) or one a head (3D, heads first), whose rows each head's chains read from the graph input.

It is not bit-exact with the QDQ graph: the graph rounds each normalised probability to uint8 before `·V`; the op
keeps them unnormalised and divides each output once. An output can differ from the graph's by about a code;
accuracy against float attention is the same, and it is much cheaper than rounding every probability exactly.

## Folded operators

These never become kernels of their own:

- **ReLU** folds into the Dense or Conv2D before it; a constant power-of-two scale folds into its output shift.
- **MaxPool** folds into the Conv2D before it, as above.
- **ReduceMean / ReduceSum** over a set's rows fold into the Dense before them (see Dense and MatMul).
- **BatchNormalization** must already be folded into the preceding Conv2D or Dense: QKeras `QConv2DBatchnorm`, a
  float Dense followed by BatchNormalization (hls4ml folds both), or an ONNX export that folds Conv +
  BatchNormalization (PyTorch in eval mode, onnxruntime `quant_pre_process`). An unfolded BatchNormalization is
  refused, because its per-channel scale folds exactly only into float weights.
- **Flatten / Reshape** of one sample to `[1, K]` between a Conv2D and a Dense, and a Reshape regrouping the rows a
  fused pool reads.
- **Transpose** of the last two axes, into a Dense or MatMul (see above); not on AIE1.
- **Slice, Split and Concat** along the boundaries of the producing layer's tiles. A slice that cuts through a tile,
  or chained slices, are refused.

## Model structure and data movement

- Layers hand data over directly, tile to tile, when both sides agree on the layout: a buffer to its one reader
  (shared memory where the two tiles neighbour, else a DMA copy), one buffer to several readers (a DMA broadcast), and
  on AIE-ML and AIE-MLv2 several buffers into one, in order (an ordered packet merge, as where a split layer feeds an
  unsplit one). Otherwise a memory tile reorders it on AIE-ML and AIE-MLv2 (one stage); AIE1 has no memory tile, so a
  layout mismatch there is refused.
- A tile's DMA has 16 buffer descriptors; the compiler counts them on every generation and refuses a design that needs
  more, before the AIE compiler runs. A graph input or output whose direct walk would need more goes through a memory
  tile on AIE-ML and AIE-MLv2; on AIE1, give the boundary Dense a stream end.
- An output may feed several layers (branches, residual Adds); each consumer is planned separately.
- The graph input and output move over PLIO ports, split to match the first and last layers' tiles.
- Placement uses every column from column 1; its layout packs east from the device's first column with PL interfaces,
  next to the PLIOs, and takes the columns before it last, as each column between a kernel and its PLIO adds about 8
  cycles of latency. `AIEConfig: ColumnStart` fixes where the placement region starts.
- Not implemented: more than one memory-tile stage between two layers, and AIE-to-PL-to-AIE paths inside a model.

## Frontends

One run of the graph computes `AIEConfig.Iterations` inferences (default 8): the frames the simulators and the host
stream through it.

- **ONNX** (recommended): quantized QDQ graphs. Export convolutions channels-last, as `input [N,H,W,C] ->
  Transpose(0,3,1,2) -> Conv`; a graph whose input is NCHW is not reinterpreted. Opset 21 or later is needed for
  int16 QuantizeLinear. Axes of extent 1 are dropped (a sequence-first `[T, 1, D]` is `[T, D]`); inputs and outputs
  keep their declared shapes. Attention as exporters emit it -- a packed Q, K, V projection, all heads in one op --
  is rewritten head by head. A 4-bit integer tensor (INT4, UINT4) is refused: no kernel computes in fewer than 8
  bits, and int8 holds its values exactly.
- **hls4ml**: Keras 3 and QKeras v3 through hls4ml 1.4 (or the upstream commit in the README). Supported layers:
  Dense, Conv2D, DepthwiseConv2D, QConv2DBatchnorm, MaxPooling2D, Flatten, ReLU activations and LayerNormalization.
  Precisions must be fixed-point: a float model (float, bfloat16) goes through the ONNX frontend.
  A SeparableConv2D must be split into its depthwise and pointwise layers. Convert with `bit_exact=True`, as without
  it hls4ml drops a trailing quantizer. hls4ml rewrites a Dense on a rank-3 input into a PointwiseConv1D that loses
  its weight quantizer under `bit_exact`; use the ONNX frontend for such models.
