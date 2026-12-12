# Distributed Convolution and Network-on-Memory for Aquabolt-XL

## Acknowledgement and project context

This work extends Samsung's [Aquabolt-XL PIM Simulator](https://github.com/SAITPublic/PIMSimulator). Credit for the original simulator, architecture, ISA, and benchmarks belongs to Samsung and the original authors. The upstream simulator builds on DRAMSim2. See [README_original.md](README_original.md) for the original architecture and programming documentation; architectural descriptions there may differ from this research version.

These research extensions were developed at the **High-Performance Low-Power (HPLP) Laboratory, University of Virginia**, under Prof. Mircea Stan, as part of the **GPU-PIM Co-design project funded by the Laboratory for Physical Sciences (LPS) and Booz Allen Hamilton**. They are not part of Samsung's original release.

## Implementation status

> **Research prototype:** Non-NoM functional convolution is operational and has passed the default 64×224×224 regression. Standalone 2×2 max pooling and resident convolution-to-pooling execution are implemented and tested. Validation coverage is described below; it does not establish arbitrary-shape support. Timing results remain subject to the simulator's modeling assumptions. Compatibility of all original benchmarks has not been established.

## Overview

Aquabolt-XL is an HBM-based, bank-level Processing-in-Memory (PIM) architecture. PIM units execute microcode held in a Control Register File (CRF), with execution driven through memory commands.

This extension explores **activation-stationary distributed convolution** instead of lowering convolution to GEMM. Activations are partitioned across banks, local PIM arithmetic computes partial results, and a proposed **Network-on-Memory (NoM)** supports exchanges between partitions. The objective is to reduce activation replication, data rearrangement, and intermediate transfers through the memory controller.

The data placement supports consecutive resident convolution layers followed
by terminal max pooling through the shared VGG block runner. Isolated blocks
are implemented; pooled-output preparation for chaining entire blocks remains
future work.

## Architectural extensions

### Register files and ISA

Each PIM unit has 16 entries in each of `GRF_A`, `GRF_B`, and the newly added `GRF_C`. Each vector entry holds a 256-bit burst, or 16 FP16 elements.

The main instruction and control extensions are:

- **Four nested `JUMP` levels:** Instructions explicitly select one of four loop-counter slots. Each slot records the associated jump's CRF address and remaining backward branches. A taken jump decrements its counter; completion reloads the programmed count for reuse. Entering PIM execution resets the slots to `-1`. These are explicitly managed counters, not an implicit loop stack.
- **`MACX`:** A specialized multiply-accumulate uses a selected jump counter's remaining count for operand indirection. If that count is uninitialized, it uses `2 * src1Idx - 1`. The `GRF_A` source index is the encoded source offset plus this count, wrapped to 16 entries. The destination index parameter is the count modulo `src1Idx`; in the convolution's auto-indexed `GRF_B` path, the actual register index is `(column - index_parameter + 1) mod 16`. The other source is the selected even/odd bank. Thus operand selection depends on both loop state and the triggering memory command.
- **`REDUCE`:** A local register reduction using transposed register-file accesses. For each source register, its 16 FP16 lanes are summed and accumulated into one selected lane of the corresponding destination register. The destination lane is selected by a jump-counter slot, defaulting to lane 15 before initialization. Convolution uses this to accumulate `GRF_B` reductions into `GRF_C`. It is not an inter-PIM network reduction.

The implementation also changes instruction encoding/decoding, register addressing, and execution control. See [PIMCmd.h](src/PIMCmd.h), [PIMCmd.cpp](src/PIMCmd.cpp), and [PIMRank.cpp](src/PIMRank.cpp). Generated convolution microcode is in [PIMCmdGen.h](src/tests/PIMCmdGen.h).

### Bank/PIM organization

Each simulated pseudo-channel contains four bank groups, four banks per group, and eight PIM units. Each PIM unit is associated with two banks in different bank groups:

| PIM unit | First bank | Second bank |
|---|---|---|
| 0–3 | BG0, local bank 0–3 | BG1, corresponding local bank |
| 4–7 | BG2, local bank 0–3 | BG3, corresponding local bank |

The mapping is implemented by `bankId()` and `pimblockID()` in [Configuration.h](src/Configuration.h). Even/odd bank selection in this version follows **bank-group parity**.

## Network-on-Memory

The proposed physical organization has **four 256-bit intra-bank-group buses**, one per bank group, and a **shared 64-bit inter-bank-group bus**. The intra-BG buses allow independent communication across the four groups; the narrower shared inter-BG resource would require serialization.

The current code implements specific communication operations:

| Operation | Implemented communication |
|---|---|
| `NOM1` | Directional copies between corresponding banks in BG0/BG2 and BG1/BG3, with source/destination column selection; used for halo fill. |
| `NOM2` | Left or right cyclic rotation of bank contents within each BG, applied across all four BGs; used for partial-result alignment. |

These operations are implemented in `PIMRank::doNOM()`. They are scheduled through CRF microcode and memory transactions, with barriers and mode changes in the convolution driver. NoM handles exchanges within a simulated channel; transfers crossing channel boundaries still use explicit memory reads and writes.

**Timing-model boundary:** The 256-bit and 64-bit widths describe the proposed architecture. The current implementation does not explicitly model separate buses with width-dependent transfer latency, arbitration, or contention. NoM commands execute through the simulator's existing command path. Results therefore evaluate the implemented command schedule, rather than a fully modeled physical NoM interconnect.

![Proposed NoM architecture showing four bank groups, eight PIM units paired across BG0/BG1 and BG2/BG3, four 256-bit intra-BG buses, and a shared 64-bit inter-BG bus.](figures/nom.png)

*Proposed NoM organization within one pseudo-channel. Each PIM connects corresponding banks in adjacent BG pairs. Bus widths and serialization/deserialization depict the architectural proposal; their separate latency and contention are not explicitly modeled, as described above.*

## Distributed convolution

![Example placement of a 64-channel, 224-by-224 activation tensor across a PIM unit's even and odd banks, with 14-element interior tiles and 16-channel slices.](figures/data_placement.png)

*Example activation placement for a 3×3 convolution. The 64 input channels are divided into 16-channel slices across the paired banks; 14-element interior tiles leave space for halo values. “Even” and “odd” refer to bank-group parity in this version.*

The execution path in [PIMKernel.cpp](src/tests/PIMKernel.cpp) has four phases:

1. **Halo fill:** Make neighboring activation boundaries available to each partition. Without NoM, the driver queues explicit read/write transfers. With NoM, `NOM1` handles intra-channel exchanges, while channel-boundary exchanges remain explicit transfers.
2. **Partial-result computation:** Broadcast weights and execute local convolution microcode using `MACX`, nested jumps, and local `REDUCE` operations. Partial results are staged through register files and stored in banks.
3. **Partial-result alignment:** Move boundary partial results to the locations required for accumulation. The NoM path uses `NOM2` bank rotations plus explicit channel-boundary transfers; the comparison path uses explicit transfers throughout.
4. **Final accumulation:** PIM `FILL` and `ADD` sequences combine aligned contributions and write the final outputs back to banks.

![Halo fill between corresponding banks in BG0 and BG2 over the proposed shared inter-bank-group bus.](figures/halo_fills.png)

*Halo fill through inter-BG copies (`NOM1`), illustrated by the colored paths between BG0 and BG2; the operation also supports corresponding transfers between BG1 and BG3. This uses the proposed shared 64-bit inter-BG bus, whereas alignment below uses the intra-BG buses. Channel-boundary halo transfers remain explicit memory reads and writes; bus-width-dependent timing is not explicitly modeled.*

![Partial-result alignment using cyclic transfers among the four banks within each bank group.](figures/alignment.png)

*Partial-result alignment through intra-BG bank rotations (`NOM2`), illustrated by the colored paths. The driver also issues explicit transfers at channel boundaries, which are outside this single-pseudo-channel view.*

The current kernel is specialized around a **3×3 convolution** and its bank layout. It contains fixed three-row loops, 14-entry interior tiles, width tiling in units of 28, and output-channel iteration in groups of 64. Environment variables expose dimensions, but do not imply support for arbitrary shapes or kernel sizes. Use the supplied sweep configurations as the documented experiment set.

Activation placement now assigns an even number of spatial rows to each PIM,
so allocation boundaries align with stride-2 pooling. The selector chooses the
smallest even divisor of the activation height that fits complete, equally sized
channel stripes for all width tiles. All 64-channel input chunks for a spatial
row remain in the same PIM allocation. Unsupported shapes are rejected rather
than silently truncated. Placement, execution, and output retrieval use the same
selector (`src/tests/ConvPlacement.h`).

The non-NoM Python sweeps configure the smallest power-of-two channel group
that retains the selected active placement. Unused channels are excluded from
convolution's active transaction schedule:

| Spatial size | Configured channels | Rows per PIM | Active channels |
|---|---:|---:|---:|
| 448×448 | 64 | 28 | 64 |
| 224×224 | 64 | 8 | 56 |
| 112×112 | 8 | 14 | 8 |
| 56×56 | 2 | 14 | 2 |
| 28×28 (32×28 storage) | 1 | 8 | 1 |

These counts apply to the supplied depths, which are multiples of 64. Complete
channel stripes can leave more than one or two channels idle. Logical 28×28
uses 32×28 storage and clears storage-only rows before every convolution;
padding overhead is included in execution and traffic counts. Spare-channel
batch scheduling and throughput normalization are not implemented by this change.

### Reusing kernels across layers

`PIMKernel` exposes a resident convolution tensor descriptor (`ConvTensor`) with
logical dimensions, a half-open DRAM row interval, and active-channel count.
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
64; pooling uses the separate API below, and general graph execution is not provided. Preload and
readback use one physical-layout traversal. Conventional halo and alignment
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

Rebuild and regenerate microcode after this experimental encoding change;
previously encoded indexed/ReLU instruction words use the older positions.
A self-contained prompt for a later three-bit selector design is saved in
[UNIFIED_INDEX_SELECTOR_PROMPT.md](UNIFIED_INDEX_SELECTOR_PROMPT.md).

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
DRAM rows as its input. No compaction across PIM units is attempted.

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

### Tests and timing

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
hardware-counter measurements. The convolution sweep scripts continue to run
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

### Block validation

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

## Building and running

Run all commands below from **`PIMSimulator-NoM`**, not the enclosing gem5 repository:

```bash
cd PIMSimulator-NoM
```

### Environment and build

Use Linux with a C++17 compiler, Conda, SCons, GoogleTest, and pthreads. The supplied environment is a Linux-specific export with pinned package builds and a developer-specific `prefix`; it is not a portable macOS environment specification. Create it with an explicit environment name:

```bash
conda env create --name pimsim -f conda_env.yml
conda activate pimsim
scons
```

The build produces `./sim` and, by default, simulator libraries under `libdramsim/`. Using `NO_STORAGE=1` with `scon` selects the no-data performance mode; it does not validate numerical outputs. The build reads GoogleTest include/library paths from `CONDA_PREFIX` and defaults to 32 parallel jobs. `NO_LIBRARY=1` can be added when only the executable is needed.

### Single convolution benchmark

Run the default workload (64 input channels, 224×224 spatial dimensions, 3×3 kernel, 64 output channels) with NoM:

Performance:
```bash
PIM_CONV_D=64 PIM_CONV_H=224 PIM_CONV_W=224 PIM_CONV_NOM=1 \
  ./sim --gtest_filter=PIMBenchFixture.conv
```
Functionality:
```bash
PIM_CONV_D=64 PIM_CONV_H=224 PIM_CONV_W=224 PIM_CONV_NOM=1 \
  ./sim --gtest_filter=PIMKernelFixture.conv
```

Run the same distributed convolution without NoM:

Performance:
```bash
PIM_CONV_D=64 PIM_CONV_H=224 PIM_CONV_W=224 \
  ./sim --gtest_filter=PIMBenchFixture.conv
```
Functionality:
```bash
PIM_CONV_D=64 PIM_CONV_H=224 PIM_CONV_W=224 \
  ./sim --gtest_filter=PIMKernelFixture.conv
```

**`PIM_CONV_NOM` is a presence flag:** setting it to `0` also enables NoM. Unset it to disable NoM.

| Variable | Default | Meaning |
|---|---|---|
| `PIM_CONV_D` | 64 | Input depth |
| `PIM_CONV_H` | 224 | Input height |
| `PIM_CONV_W` | 224 | Input width |
| `PIM_CONV_K` | 3 | Kernel-size parameter; retain 3 for the implemented kernel |
| `PIM_CONV_COUT` | Input depth | Output-channel count; retain the supplied experiment values |
| `PIM_CONV_NOM` | Unset | Enable NoM when present |

The benchmark uses [system_hbm_64ch.ini](system_hbm_64ch.ini), including its `NUM_CHANS` setting. These simulated channels correspond to the simulator's independently controlled pseudo-channels. The kernel checks several layout constraints, including positive width divisible by 28, working-channel count divisible by `width / 28`, and compatible per-PIM allocation. These checks do not establish general shape support.

The performance benchmark constructs its workload from dimensions; generating reference `.npy` files is not required for this path.

To inspect available benchmark names:

```bash
./sim --gtest_list_tests
```

Legacy performance filters include `PIMBenchFixture.gemv`, `.mul`, `.add`, and `.relu`. Their continued presence does not establish compatibility with the modified architecture; avoid treating an unfiltered full-suite run as a validated workflow.

## Performance experiments

### Functional convolution sweep (non-NoM)

Run the sequential functional sweep with a Python environment containing NumPy,
SCons, and the simulator build dependencies:

```bash
python3 run_conv_functional_sweep.py
```

The script builds with `scons NO_STORAGE=0 NO_LIBRARY=1`, then generates and
checks each case in a separate simulator process. It always removes
`PIM_CONV_NOM` from the child environment. To inspect cases without building or
running:

```bash
python3 run_conv_functional_sweep.py --list
```

The nine default cases include the seven previous performance-sweep shapes
(with output depth equal to input depth) and the VGG transitions 64→128 at
112×112 and 128→256 at 56×56. These are a finite regression matrix, not an
exhaustive enumeration of every dimension accepted by the mapping. Running the
sweep establishes which cases pass; their presence in the list is not a claim
that they have all been numerically validated already.

Each run creates `logs/functional_conv_<UTC timestamp>/` with isolated `.npy`
references, configuration copies, generation/simulation logs, GoogleTest XML,
and `summary.json`. Tracked baseline data and `system_hbm_64ch.ini` are left
unchanged. The script continues after a failed case and returns a nonzero exit
code if any case fails; use `--stop-on-error` to stop at the first failure.

```bash
# Reuse a freshly built storage-enabled executable:
python3 run_conv_functional_sweep.py --no-build --sim ./sim

# Supply other supported shapes, one case per line:
# configured_channels input_depth height width output_depth
python3 run_conv_functional_sweep.py --cases my_conv_cases.txt
```

Custom case files accept blank lines and `#` comments. Channel counts must be
powers of two; the current mapping's even-row and complete-stripe constraints
still apply. `--seed` controls deterministic data generation and `--output-dir`
selects a new results directory. Large cases can take substantial time and disk
space because all references and logs are retained.

`data/conv/gen_sweep_data.py` generates dense signed FP16 inputs and weights
scaled by 0.125, then computes a NumPy FP32-accumulated 3×3, stride-1,
zero-padding-1 convolution followed by ReLU and FP16 conversion. The original
`gen_conv.py` and baseline data are unchanged. Simulation uses the existing
FP16 acceptance tolerances; these checks do not imply bitwise equivalence to
FP32 accumulation.

For a single custom functional run, `PIM_CONV_D`, `PIM_CONV_H`, `PIM_CONV_W`,
`PIM_CONV_COUT`, and `PIM_CONV_K` select dimensions. `PIM_CONV_DATA_DIR` selects
matching `input.npy`, `weight.npy`, and `output.npy`; mismatched file shapes fail.
`PIM_SYSTEM_CONFIG` selects a configuration copy. With these variables unset,
the original default functional command and data remain valid. Functional
convolution explicitly fails in a `NO_STORAGE=1` build.

### Project performance sweep (non-NoM)

Use the project-specific runner for PIM convolution timing:

```bash
python3 run_conv_performance_sweep.py
```

It builds with `scons NO_STORAGE=1 NO_LIBRARY=1` by default and runs only
`PIMProjectBench.conv`, explicitly without NoM. No reference generation or NumPy
installation is required for timing. The older `run_conv_pimbench_sweep.sh`
remains available for broader research and is not the class-project runner.

The project benchmark reuses `loadConvTensor(..., true)` and
`executeConvLayer(..., false)`, followed by `runPIM()`. It measures the complete
existing convolution schedule (including final-writeback ReLU, halo fill,
weight-load transactions, computation, alignment, and accumulation) with input
activations assumed resident. It excludes initial activation upload and final
host readback. It does not execute the legacy non-PIM traffic baseline or report
that baseline's speedup ratio. Results are raw simulated cycles; no batch-size
or spare-channel normalization is applied.

Both project runners share the same default nine-case matrix and five-column
custom case-file format through `conv_sweep_common.py`. Run correctness first,
then optionally enforce matching successful functional cases:

```bash
python3 run_conv_functional_sweep.py --cases my_conv_cases.txt
python3 run_conv_performance_sweep.py --cases my_conv_cases.txt \
  --functional-summary logs/functional_conv_<timestamp>/summary.json
```

With `--functional-summary`, missing or failed cases are rejected before building
or timing. Without it, performance results explicitly record functional
validation as `not_checked`; performance success is not correctness evidence.

```bash
python3 run_conv_performance_sweep.py --list
python3 run_conv_performance_sweep.py --no-build --sim ./sim --stop-on-error
```

`logs/performance_conv_<UTC timestamp>/` contains per-case configuration copies,
console logs, GoogleTest XML with a `pim_cycles` property, and `summary.json`.
Each result records dimensions, configured/active channels, rows per PIM,
cycles, build mode, non-NoM selection, validation status, and exit status. Failed
cases retain their logs and cause a nonzero overall exit code. The tracked
configuration is never edited.

`--no-build` requires an existing project-capable no-storage executable; the
benchmark rejects a storage-enabled build. Both SCons modes still produce the
same `./sim`, so let the respective runner rebuild when switching modes.

### Run the supplied sweep

Build the performance executable first, then run on Linux with GNU `sed`:

```bash
env -u PIM_CONV_NOM bash run_conv_pimbench_sweep.sh
```

This legacy script retains its historical channel counts and runs each
configuration twice, without and with NoM. For the current non-NoM project
evaluation, use the Python sweep runners, which use 8 channels at 112×112
and 2 at 56×56.

| Input depth × height × width | Simulated channels |
|---|---|
| 64 × 448 × 448 | 64 |
| 64 × 224 × 224 | 64 |
| 128 × 224 × 224 | 64 |
| 128 × 112 × 112 | 16 |
| 256 × 112 × 112 | 16 |
| 256 × 56 × 56 | 4 |
| 512 × 56 × 56 | 4 |

It temporarily edits `NUM_CHANS` in `system_hbm_64ch.ini` and restores the file through an exit trap. Do not run concurrent sweeps against the same configuration file. It logs full console output to `logs/pimbench_conv_sweep_<UTC timestamp>.log` and records each case's exit status. By default, it continues after a failed case.

Optional settings include `LOG_DIR`, `LOG`, `STOP_ON_ERROR=1`, and `REBUILD=1`. For example:

```bash
env -u PIM_CONV_NOM STOP_ON_ERROR=1 REBUILD=1 \
  BUILD_CMD='scons NO_STORAGE=1' bash run_conv_pimbench_sweep.sh
```

The legacy script now defaults to `REBUILD=1` and `BUILD_CMD='scons NO_STORAGE=1 NO_LIBRARY=1'`, so it explicitly builds the no-storage performance executable. Use `REBUILD=0` only to reuse an executable already built in that mode. Also unset inherited `PIM_CONV_K` and `PIM_CONV_COUT`, or leave them at the documented defaults, to reproduce the supplied experiment set.

### Collect and interpret results

For each invocation, the benchmark prints cycles for PIM disabled, cycles for PIM enabled, and a `Speed-up` ratio. To inspect the relevant lines in a saved log:

```bash
rg 'Finished|PIM enabled|PIM disabled|Cycle :|Speed-up' logs/pimbench_conv_sweep_*.log
```

For a direct NoM comparison, pair the **PIM-enabled cycle counts** for the same shape and channel count. The ratio `cycles_without_NoM / cycles_with_NoM` measures the modeled improvement from NoM under this implementation.

The benchmark's printed `Speed-up` instead divides its non-PIM cycle count by its PIM cycle count. **The non-PIM convolution path remains a memory-traffic baseline with an explicit implementation TODO; it is not a complete CPU/GPU convolution execution model.** The test also asserts that this ratio exceeds 2×, so a failed test may reflect that threshold rather than a simulator execution failure. Inspect logs and exit statuses before using results.

## Current scope and future work

The current scope includes non-NoM convolution with final-writeback ReLU, standalone max pooling, and configurable resident VGG-style blocks. Broader workload/baseline evaluation remains to be completed for sequences such as:

```text
Conv → ReLU → Conv → ReLU → MaxPool
```

Future work includes broader functional coverage, testing the original benchmarks after the architectural changes, pooled-output preparation for subsequent blocks, and end-to-end evaluation across complete CNN blocks. More detailed NoM bandwidth/contention modeling and broader convolution configurations are possible extensions; neither is claimed as complete here.

## Authors and licensing

**Kavish Ranawella and Ersin Cukurtas**
High-Performance Low-Power (HPLP) Laboratory
Department of Electrical and Computer Engineering
University of Virginia

The existing [Samsung PIMSimulator license](LICENSE-PIMSimulator) and [DRAMSim2 license](LICENSE-DRAMSIM2) remain applicable to their respective code. The Samsung license restricts use to non-commercial, personal or academic research purposes; consult the license text for its terms. Original copyright notices and [upstream documentation](README_original.md) are retained.
