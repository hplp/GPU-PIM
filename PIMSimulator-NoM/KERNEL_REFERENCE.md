# Kernel implementation reference

This guide contains the operator APIs, ISA indexing details, numerical checks,
and recorded development measurements for this research simulator. Start with
[README.md](README.md) for the architecture and runnable examples, or
[VGG_BLOCK_SWEEPS.md](VGG_BLOCK_SWEEPS.md) for workload catalogs and result metrics.

## Contents

- [Resident convolution API](#resident-convolution-api)
- [Max pooling](#standalone-max-pooling-non-nom)
- [VGG block composition](#configurable-vgg-style-blocks-non-nom)

## Resident convolution API

`PIMKernel` exposes a resident convolution tensor descriptor (`ConvTensor`) with
logical dimensions, a half-open DRAM row interval, active-channel count, and
`storage_height`. Logical 28×28 uses 32 storage rows. `burstCount()` describes
logical data; `storageBurstCount()` includes storage padding.
Single-layer tests and the convolution benchmark share these entry points:

```cpp
auto input = kernel->loadConvTensor(input_data, /*begin_row=*/0);
auto first = kernel->executeConvLayer(weights1, input, /*use_nom=*/false);
auto second = kernel->executeConvLayer(weights2, first.output, /*use_nom=*/false);
std::vector<BurstType> output(second.output.burstCount());
kernel->readConvTensor(second.output, output.data());
kernel->runPIM();
```

Each convolution still includes its existing final-writeback ReLU. These methods
support the existing 3×3, same-size convolution mapping with depths divisible by
64; pooling uses the separate API below, and general graph execution is not provided. Preload, readback, and padding initialization use one physical-layout traversal.
`writeConvTensor()` uploads only logical elements; `clearConvPadding()` zeros
storage-only rows before each convolution. Those zero writes carry the
`CONV_PADDING_ZERO` tag and are included in block timing/data counts. Conventional halo and alignment
copies share one buffered transfer executor, preserving read-before-write order.

Descriptors carry no host activation data. Weights, uploaded input data, and
readback buffers must remain alive until their queued transactions have drained.
`executeConvLayer` performs the existing internal synchronization but does not
promise that its final writes have drained when it returns; a subsequent layer
uses the same ordered transaction stream. Call `runPIM()` before examining host
results or reusing host buffers. `loadConvTensor(..., true)` describes already
resident input without issuing preload writes, preserving the legacy benchmark
timing boundary.

Outputs start immediately after their input allocation. `ConvLayerResult` also
reports `scratch_end_row`; rows from `output.end_row` to that bound are temporary.
A following layer may reuse that scratch. This is suitable for a sequential
block, but callers must keep other live tensors outside those allocations.
Reserved-row bounds are checked; automatic allocation for branches/residuals is
not provided. Legacy convolution entry points remain available.

Functional and benchmark fixtures use the common `makeTestMemory` /
`makeTestKernel` helpers in `TestCases.h`; `PIMTestConfig` selects the device and
system configuration. The kernel channel count comes from the loaded simulator
configuration rather than a functional-fixture constant.

## Standalone max pooling (non-NoM)

`executeMaxPool()` implements FP16, no-padding, 2×2 max pooling with stride 2.
Its input is an existing convolution-layout `ConvTensor`, including completed
Conv→ReLU output. All input channel groups and each pair of activation rows stay
in their original PIM unit. The kernel performs no halo fill, cross-PIM copy,
partial-result alignment, or host-side numerical computation.

Each bank has two channel chunks with 14 horizontal positions each. Seven
horizontal pairs per chunk map to registers 1–7 and 9–15. GRF_A holds the
even-bank maxima, and GRF_B holds the odd-bank maxima. An input pair at columns
`1+16*s+2*p` and `2+16*s+2*p` uses register `8*s+p+1`, where `s` is 0 or 1 and
`p` is 0 through 6. Registers 0 and 8 are unused by pooling. Every SIMD lane remains a separate channel. Adjacent logical
activation rows are `depth/64` physical DRAM rows apart.

### ISA and microcode

- `MAX` occupies previously reserved opcode 7; existing opcode values are
  preserved. It compares
  FP16 vectors lane by lane and returns operand bits, with no rounding for
  finite values. It permits a GRF destination and at most one bank source.
- A two-bit `PIMIndexMode` field selects legacy indexing (0), even-aligned
  pairs (1), odd-aligned pairs (2), or segmented direct indexing (3). The field
  occupies the common bits **[18:17]** for FILL, MOV, ADD, MUL and MAX.
  FILL/MOV's ReLU flag is at bit **20**. Opcode, operand types, register-index
  fields, repeat counts, `grfFull_`, and `isAuto_` retain their locations.
  Mode 0 preserves existing `isAuto_`/`grfFull_` behavior.
  Explicit modes use all 16 GRF entries, regardless of those legacy flags.

  For a column `c`, define `s=c/16` and `l=c%16`:

  | Mode | Register index | Valid columns |
  |---|---|---|
  | 1: even pairs | `8*s + l/2` | 0–31 |
  | 2: odd pairs | `8*s + (l+1)/2` | 1–14, 17–30 |
  | 3: segmented direct | `8*s + l` | 0–7, 16–23 |

  Integer division is used. Mode 1 maps 0/1→0, 14/15→7, 16/17→8, and
  30/31→15. Mode 2 maps 1/2→1, 13/14→7, 17/18→9, and 29/30→15;
  it rejects segment-boundary columns instead of crossing segments. Pooling
  FILL/MAX instructions use mode 2. Its FILL bank stores use mode 3 so columns
  1–7 select GRF 1–7 and columns 17–23 select GRF 9–15. This explicitly avoids
  ordinary `column%16` indexing, which would alias the two channel chunks.
- MAX follows maximum-number semantics: a single NaN yields the numeric
  operand, two NaNs yield canonical FP16 qNaN, and equal zeros select +0 if
  either is +0. Pooling does not apply ReLU; standalone negative inputs are
  supported.
- `getMaxPoolCmds()` generates one 18-instruction CRF program. Each local
  row-pair/channel-group uses two repeated FILLs, six MAX/JUMP pairs, and two
  repeated FILL bank stores. An outer JUMP reuses the program for the remaining
  local blocks. Initial values are loaded, never initialized to zero.
- A FILL with a bank destination and GRF source is a repeated store, triggered
  only by WRITE commands. Its four-bit repeat count stays at [16:13]. Legacy
  NOP writeback and its 15-bit repeat count at [27:13] remain unchanged; NOP
  carries no indexing selector. This avoids moving its control fields to make
  space for indexing. MACX and `isAuto_` remain separate for now.

Rebuild the simulator and generate new microcode when changing this experimental encoding;
previously encoded indexed/ReLU instruction words use the older positions.
A future three-bit selector could unify MACX and legacy auto-indexing; that
selector is not implemented.

A bank read triggers each load/MAX through the existing PIM command timing
path. MAX uses the same modeled command cadence as vector ADD; no separate
comparator pipeline latency is introduced. This is an architectural timing
assumption, not a validated physical comparator implementation. All source
reads, destination writes, CRF programming, and mode transitions remain in the
simulated schedule.

### Pooled output and API

The returned `PoolTensor` retains its source placement as metadata. Its logical
shape is `C×H/2×W/2`. Each bank stores the two seven-position output chunks at
columns 1–7 and 17–23; remaining columns are unused. Each PIM uses half as many
physical DRAM rows as its input. For logical 28×28, pooling processes the 32×28
allocation and readback returns only the logical 14×14 result. No compaction across PIM units is attempted.

```cpp
auto input = kernel->loadConvTensor(input_data);
auto output = kernel->executeMaxPool(input);
std::vector<BurstType> result(output.burstCount());
kernel->readMaxPool(output, result.data());
kernel->runPIM();
```

The default destination starts at `input.end_row`. An explicit disjoint
`output_begin_row` can be supplied. Overlapping input/output and reserved rows
are rejected. Upload/readback buffers must survive until queued transactions
are drained. As with convolution, `executeMaxPool()` queues final writes;
`runPIM()` completes them. Passing `conv_result.output` directly to pooling
requires no intermediate host read/reload.

`PoolTensor` is intentionally different from `ConvTensor`: seven-position
pooled segments do not have the convolution input layout. Rearranging pooled
output for a subsequent VGG block is future work. This implementation also
retains the completed convolution output in DRAM; eliminating that materialization
through convolution/pooling fusion is not implemented.

### Functional tests and development timing

Generate the file-backed reference data with a Python environment containing NumPy:

```bash
python3 data/maxpool/gen_maxpool.py
```

The default files are written beside the generator, regardless of the working
directory: `data/maxpool/input.npy` (64×224×224 FP16 CHW), `output.npy`
(64×112×112 FP16 CHW), and `metadata.json` (shape, seed and pooling parameters).
There are no pooling weights. The reference is a direct NumPy 2×2, stride-2 max
with no padding. Default inputs are signed; `--relu-input` generates nonnegative
input representative of Conv→ReLU output. Pooling itself never applies ReLU.

```bash
scons NO_STORAGE=0 NO_LIBRARY=1
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMKernelFixture.maxpool
env -u PIM_CONV_NOM ./sim --gtest_filter='MaxPoolInstructionTest.*:PIMMaxPool.*'
```

`PIMKernelFixture.maxpool` loads these `.npy` files, derives the workload shape
from the input, and checks that the output shape is exactly C×H/2×W/2. Set
`PIM_POOL_DATA_DIR` to use a different directory. The reference and input must
both be FP16 CHW arrays. Missing files and mismatched shapes fail explicitly.

For a different dataset without replacing the default files:

```bash
python3 data/maxpool/gen_maxpool.py --depth 128 --height 8 --width 56 \
  --directory data/maxpool/custom_128x8x56 --seed 1113 --relu-input
env -u PIM_CONV_NOM PIM_POOL_DATA_DIR=data/maxpool/custom_128x8x56 \
  ./sim --gtest_filter=PIMKernelFixture.maxpool
```

The generator accepts positive channel counts and even spatial dimensions;
simulator runs still require the existing convolution-compatible placement
constraints. The functional file-backed test reads dimensions from the files;
the timing test continues to use `PIM_POOL_D/H/W` and does not load `.npy` data.

Tests compare pooled output bit-for-bit. Additional deterministic in-code
references exercise all winning corners,
ties, negative windows, poisoned halo columns, and input preservation. Additional
cases cover depths 64/128/256/512, bank/channel boundaries, nonzero base rows,
and an explicit output allocation before the input. An integration test consumes
resident Conv→ReLU output without an intermediate read/reload. Instruction tests
cover every column in both pair modes, segmented register selection and FILL bank
writeback, common field positions, unchanged legacy repeat counts, ReLU loads
and stores, encoding round trips for all supported opcodes/modes, NaNs,
infinities, and signed zeros.

After functional validation:

```bash
scons NO_STORAGE=1 NO_LIBRARY=1
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMProjectBench.maxpool
```

`PIM_POOL_D`, `PIM_POOL_H`, `PIM_POOL_W`, and `PIM_POOL_INPUT_ROW` select the
performance workload (defaults: 64, 224, 224, 7). The timing entry point uses
exactly the same pooling scheduler, assumes input is resident, and excludes
activation upload and host readback. It reports raw `pim_cycles`. XML properties
also give **derived** vector-read, vector-write, and MAX-operation counts, not
hardware-counter measurements. These derived operations include storage padding
when present; logical upload/readback excludes that padding. The convolution sweep scripts continue to run
convolution cases only.

Measured with the current 64-channel configuration and `NO_STORAGE=1`, after
functional validation:

| Input C×H×W | Input base row | Active channels | Pooling cycles |
|---|---:|---:|---:|
| 64×224×224 | 7 | 56 | 3,288 |
| 512×8×56 | 11 | 2 | 5,840 |

These measurements include kernel setup and execution, exclude upload/readback,
and use the MAX timing assumption above. They are not speedups against another
pooling implementation.

## Configurable VGG-style blocks (non-NoM)

For sequential functional and performance sweeps covering supported VGG13/16/19
block shapes and synthetic depth-scaling cases, see [VGG block sweeps](VGG_BLOCK_SWEEPS.md).

`executeVggBlock(weights, input)` executes one or more existing 3×3 Conv→ReLU
stages followed by the existing 2×2/stride-2 max pooling kernel. The default
functional workload is the VGG13-style sequence **64→64→64**, at 224×224,
producing 64×112×112 output. This uses the project's existing bias-free
convolution semantics. It is a block workload, not a complete trained network.

A channel sequence contains the input depth followed by the output depth of
each convolution. Two, three, and four convolutions can represent VGG13/16/19
block depths; early blocks in VGG16/19 can also contain two convolutions. Channel
expansion/reduction is supported between stages within the existing placement
constraints. Three-channel input and unsupported spatial dimensions remain
outside scope. Pooled output is still the terminal block layout: feeding another
block requires the previously deferred pooled-output layout preparation.

Canonical block 4 at 28×28 is supported by storing 32 physical activation rows,
while keeping all public tensor shapes and references logical. Padding is
zeroed before each convolution; only the logical 14×14 pooled result is read
back. The same convolution and pooling kernels execute the padded work, whose
cycles and traffic are measured. See [block-4 sweep details](VGG_BLOCK_SWEEPS.md#logical-28x28-block-4-with-storage-padding).

### Reuse and memory lifetime

The runner is a composition of `executeConvLayer(..., false)` and
`executeMaxPool()`. It adds no ISA instructions, separate ReLU pass, intermediate
host reload, or alternate convolution/pooling implementation. Single-layer,
multi-layer, and block tests therefore use the same microcode, placement, and
transaction schedulers.

`describeConvLayer()` is shared by single-layer execution and block preflight.
`describeVggBlock()` checks every stage and the full workspace before queueing
block transactions. Data row bounds use one kernel constant consistent with
PIMRank's reserved row bit 13. Outputs append after their input; later stages
reuse dead convolution scratch while retaining earlier activation interiors.
The result contains intermediate `ConvTensor` descriptors, final `PoolTensor`,
and the highest exclusive workspace row. These are metadata; buffers for input,
weights, and host readback must remain alive until queued transactions drain.

```cpp
auto input = kernel->loadConvTensor(input_data);
auto block = kernel->executeVggBlock(weights, input);
std::vector<BurstType> output(block.output.burstCount());
kernel->readMaxPool(block.output, output.data());
kernel->runPIM();
```

### File-backed functional test

```bash
python3 data/vgg/gen_vgg_block.py
scons NO_STORAGE=0 NO_LIBRARY=1
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMKernelFixture.vgg_block
```

The generator defaults to `data/vgg/` and writes `input.npy`, one `weight_N.npy`
and `conv_N_output.npy` per convolution, final pooled `output.npy`, a machine
manifest `block.txt`, and human-readable `metadata.json`. All tensors are FP16;
activations use CHW and weights OIHW. The manifest first line is
`input_channels height width convolution_count`, followed by the output channel
counts. Missing, mismatched, or unsupported stages fail explicitly.

The single-convolution, pooling, and VGG generators share the independent NumPy
references in `data/cnn_reference.py`. VGG weights use fan-in scaling to keep
synthetic deeper blocks well-conditioned; references accumulate convolution in
FP32, apply ReLU, and convert to FP16 after each stage. Pooling selects FP16
values exactly. Seed defaults to 1113.

For a four-convolution example with changing channels:

```bash
python3 data/vgg/gen_vgg_block.py --channels 64 128 64 128 64 \
  --height 8 --width 28 --directory data/vgg/custom_four
env -u PIM_CONV_NOM PIM_VGG_DATA_DIR=data/vgg/custom_four \
  ./sim --gtest_filter=PIMKernelFixture.vgg_block
```

The test reads the shape/channel sequence from that directory. It executes the
whole block before reading validation checkpoints; these host reads are not
part of block execution. Every intermediate and final tensor is checked against
the saved reference. In addition to the existing convolution comparator, VGG
checks require finite error and `abs_error <= 0.005 + 0.02*abs(reference)` and
report maximum absolute error and RMSE per stage. Pooling is also compared
bit-for-bit against a CPU max over the **actual** final convolution activations,
separating pooling correctness from convolution accumulation differences.

`PIMVggBlock.*` contains exact three-/four-convolution channel-change tests and
preflight checks that invalid later stages queue no execution transactions.
These tests use the existing one-channel configuration for short runtimes.

### Corresponding block timing

After validating the matching workload:

```bash
scons NO_STORAGE=1 NO_LIBRARY=1
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMProjectBench.vgg_block
```

The benchmark now reports initial activation-write cycles, block-execution
cycles, final pooled-output-read cycles, and their total. Each phase drains
before the next begins. `pim_cycles` remains an alias for block-execution cycles;
use `total_cycles` for the complete write→block→read measurement. There are no
intermediate validation checkpoints. Block execution includes all existing convolution phases,
intermediate halo preparation, fused ReLU writeback, pooling, microcode
programming, and mode transitions. Accepted host-issued read/write request
counts and host data-transfer counts are reported per phase and in total,
with per-tag breakdowns separating PIM triggers/control from data movement.
See [sweep metric definitions](VGG_BLOCK_SWEEPS.md#interpreting-the-output).
`PIM_VGG_DATA_DIR` selects the same manifest
as functional simulation; timing reads only the manifest, not numerical arrays.
Without a directory override, `PIM_VGG_CHANNELS` is a comma-separated channel
list (default `64,64,64`) and `PIM_VGG_H/W` default to 224. If a directory is
provided its manifest takes precedence. `PIM_VGG_INPUT_ROW` selects the timing
input base row (default 0). `PIM_SYSTEM_CONFIG` selects hardware configuration
as in the single-layer tests. Use matching configuration for correctness and
timing comparisons. The existing convolution sweep scripts remain single-layer
runners.

### Recorded block validation

Storage-enabled functional simulation passed the default two-convolution
64→64→64 block at 224×224, producing 64×112×112. The largest absolute
intermediate error against the independent NumPy reference was 0.001404;
pooling matched the actual final convolution output bit for bit.
Dense three- and four-convolution cases at 8×28 also passed, including
64→128→64→128 and 64→128→64→128→64 channel sequences. Separate exact
tests cover these depths and nonzero input placement. The ten-test block,
pooling, indexing, and placement regression bundle passed, as did the existing
standalone convolution fixture at 64×8×28.

Before initial/final transfer timing was added, the matching three- and
four-convolution non-NoM performance cases measured
2,177,030 and 2,891,942 cycles respectively, with `system_hbm_1ch.ini`, input
row 0, and `NO_STORAGE=1`. This is
resident block execution including kernel setup, excluding host input upload
and result readback; it is not a speedup measurement.


## Padded and phased-timing checks

These are recorded development examples, not a complete report sweep. Their
hardware, input placement, and timing boundaries must be preserved when citing
the numbers.

Padded-path validation passed exact boundary-isolation tests for two, three
and four convolutions with channel changes, nonzero base placement, and
deliberately nonzero storage beyond the logical input. Dense 64→64→64 at
28x28 also passed the independent per-stage reference checks and exact pooling;
its maximum error was 0.001221. The matching one-channel performance smoke
measured 8,612 input-write cycles, 2,882,268 block cycles and 1,679 output-read
cycles (2,892,559 total), including 896 padding-zero writes. Logical upload
and readback were 3,136 writes and 784 reads. These are reduced-depth smoke
results, not canonical 256→512 block-4 timings. Canonical two/three/four-layer
plans passed allocation checks, signed standalone pooling at 28x28 passed,
and the ten-test existing convolution/pooling/block regression bundle passed.
The full canonical block-4 simulation sweep has not been run here.

The schema-2 end-to-end smoke test (64→64→64, 8x28, one configured channel,
input row 0) passed functional validation and measured 2,204 input-write cycles,
731,148 block cycles, and 491 output-read cycles: 733,843 total. Input traffic
was 896 writes and final output traffic was 224 reads, matching the tensor
sizes exactly. Block host data traffic was 1,472 reads and 11,264 writes;
including control/PIM triggers, block request counts were 133,104 reads and
13,127 writes. Phase and per-tag sums were checked, and malformed timing/count
reports were rejected. The ten-test functional regression bundle, including
request-counter overload/drain checks and exact three/four-layer block tests,
also passed. This smoke test is not a result for the full report sweep.
