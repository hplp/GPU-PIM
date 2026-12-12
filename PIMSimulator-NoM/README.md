# Distributed Convolution, CNN Blocks, and Network-on-Memory for Aquabolt-XL

## Acknowledgement and project context

This work extends Samsung's [Aquabolt-XL PIM Simulator](https://github.com/SAITPublic/PIMSimulator). Credit for the original simulator, architecture, ISA, and benchmarks belongs to Samsung and the original authors. The upstream simulator builds on DRAMSim2. See [README_original.md](README_original.md) for the original architecture and programming documentation; architectural descriptions there may differ from this research version.

These research extensions were developed at the **High-Performance Low-Power (HPLP) Laboratory, University of Virginia**, under Prof. Mircea Stan, as part of the **GPU-PIM Co-design project funded by the Laboratory for Physical Sciences (LPS) and Booz Allen Hamilton**. They are not part of Samsung's original release.

## Implementation status

The current project workflow evaluates **non-NoM, FP16 convolution and CNN
blocks** using the same kernels for functional and performance simulation.

| Capability | Implemented behavior |
|---|---|
| Convolution | Direct 3×3, stride 1, zero padding 1, no bias; ReLU during final output generation |
| Max pooling | Bank-local 2×2, stride 2, no padding; exact FP16 value selection |
| CNN blocks | Configurable Conv→ReLU stages followed by terminal max pooling; no full intermediate activation reloads |
| 28×28 blocks | Logical 28×28 tensors in 32×28 storage; padded rows cleared before each convolution |
| Evaluation | Independent references, functional tests, sequential sweeps, phased block timing and host traffic counts |
| NoM | Separate experimental path retained; not part of the current validated non-NoM workflow |

Functional tests cover standalone operators, resident layer chaining, block
boundaries, and indexed pooling. Passing a performance test does not establish
numerical correctness for that case. Compatibility with every original upstream
benchmark has not been established. Full-network inference and preparation of
pooled output for the next CNN block remain future work.

**Documentation:** [Build and run](#building-and-running) ·
[Performance experiments](#performance-experiments) ·
[Kernel and ISA reference](KERNEL_REFERENCE.md) ·
[VGG workload and sweep guide](VGG_BLOCK_SWEEPS.md)

## Overview

Aquabolt-XL is an HBM-based, bank-level Processing-in-Memory (PIM) architecture.
PIM units execute microcode held in a Control Register File (CRF), with execution
driven through memory commands.

This extension explores **activation-stationary distributed convolution**
instead of explicitly lowering activations into an im2col matrix. Channel-packed
activations are partitioned spatially across banks; local PIM arithmetic computes
partial results, which are aligned and accumulated into completed outputs.
Consecutive convolutions consume the resident output layout directly. Terminal
max pooling reduces the logical spatial dimensions without a separate
host-side pooling pass.

The evaluated non-NoM path still uses host-mediated halo/alignment transfers
and repeated weight streaming. Resident execution does not mean zero host
traffic. A separate NoM experiment explores replacing some of those exchanges
with memory-local communication.

## Architectural extensions

### Register files and ISA

Each PIM unit has **16 entries in GRF_A, GRF_B, and GRF_C**. Each entry holds
256 bits, or 16 FP16 values. The original imported model had eight entries in
A/B and no C. The CRF remains 32 words.

| Extension | Purpose |
|---|---|
| Four `JUMP` slots | Explicit loop-counter selection for nested/reused microcode loops |
| `MACX` | Multiply-accumulate with register selection derived from loop state and triggering column |
| `REDUCE` | Local channel-lane reduction through transposed register accesses into GRF_C |
| `MAX` | Lane-wise FP16 maximum for spatial pooling |
| Column indexing | Even/odd pair selection and segmented stores using a common two-bit field |

The indexing field occupies bits **[18:17]** for FILL, MOV, ADD, MUL and MAX.
MACX and legacy auto-indexing remain separate. MAX uses the existing vector
command cadence; comparator and reduction hardware costs have not been
independently synthesized or physically validated.

See [KERNEL_REFERENCE.md](KERNEL_REFERENCE.md) for exact indexing equations,
writeback semantics, API contracts, and validation details. The implementation
is in [PIMCmd.h](src/PIMCmd.h), [PIMCmd.cpp](src/PIMCmd.cpp),
[PIMRank.cpp](src/PIMRank.cpp), and [PIMCmdGen.h](src/tests/PIMCmdGen.h).

### Bank/PIM organization

Each simulated pseudo-channel contains four bank groups, four banks per group,
and eight PIM units. The configured bank pairs are:

| PIM units | First bank | Second bank |
|---|---|---|
| 0–3 | BG0, local bank 0–3 | BG1, corresponding local bank |
| 4–7 | BG2, local bank 0–3 | BG3, corresponding local bank |

`bankId()` and `pimblockID()` in [Configuration.h](src/Configuration.h) implement
this research version's organization. Even/odd bank roles follow bank-group
parity; this is not a statement that the upstream architecture has the same
modified mapping.

## Network-on-Memory

NoM is a separate experimental communication path. `NOM1` exchanges halo data
between corresponding banks in BG0/BG2 and BG1/BG3. `NOM2` performs cyclic
within-group rotations for partial-result alignment. Channel-boundary exchanges
still require explicit transfers. See `PIMRank::doNOM()` in
[PIMRank.cpp](src/PIMRank.cpp).

The proposed interconnect has four 256-bit intra-bank-group buses and a shared
64-bit inter-bank-group bus. **Their width-dependent latency, arbitration, and
contention are not separately modeled.** NoM executes through the existing
command schedule; its results are not measurements of a fully modeled physical
interconnect.

<details>
<summary>NoM architecture and communication diagrams</summary>

![Proposed NoM architecture](figures/nom.png)

*Proposed buses and bank organization; separate bus latency/contention is not
modeled.*

![NoM halo exchanges](figures/halo_fills.png)

*Halo-fill illustration using NOM1. The non-NoM path instead issues host reads
and writes.*

![NoM partial-result alignment](figures/alignment.png)

*Alignment illustration using NOM2. The non-NoM path uses buffered host copies.*

</details>

The project performance tests reject NoM. The legacy path uses
`PIM_CONV_NOM` as a **presence flag**: even `PIM_CONV_NOM=0` enables it. Commands
below explicitly unset the variable to select the current non-NoM workflow.

## Distributed convolution

![Channel-packed activation placement](figures/data_placement.png)

*Activation placement for a 3×3 convolution: sixteen-channel SIMD slices,
14-position interior tiles, and halo columns in the configured bank roles.*

[PIMKernel.cpp](src/tests/PIMKernel.cpp) implements four phases:

1. **Halo fill:** Copy neighboring activation boundaries into halo columns;
   write zeros at global boundaries.
2. **Partial-result computation:** Stream weights, execute MACX, and reduce
   channel contributions into GRF_C. Store partial results in scratch rows.
3. **Partial-result alignment:** Copy boundary contributions to the locations
   needed for final accumulation, preserving read-before-write order.
4. **Final accumulation:** Combine aligned contributions with FILL/ADD and
   apply ReLU when generating completed outputs.

### Placement and supported dimensions

The mapping requires positive channel depths divisible by 64, an even height,
a width divisible by 28, and a complete channel-stripe allocation. It selects
an even number of spatial rows per PIM so pooling windows stay local.
Environment variables do not imply support for arbitrary convolution shapes.

Current sweep configurations are:

| Logical H×W | Storage H×W | Configured / active channels | Spatial rows/PIM |
|---|---|---:|---:|
| 448×448 | 448×448 | 64 / 64 | 28 |
| 224×224 | 224×224 | 64 / 56 | 8 |
| 112×112 | 112×112 | 8 / 8 | 14 |
| 56×56 | 56×56 | 2 / 2 | 14 |
| 28×28 | 32×28 | 1 / 1 | 8 |

Logical 28×28 is a storage-padding special case. The driver clears the four
extra rows **before every convolution** so values generated outside the
logical boundary cannot affect the next layer. Padded computation and zeroing
are included in timing and traffic counts. This does not add 14×14 convolution
or three-channel input support.

### Max pooling and resident CNN blocks

The same convolution and pooling APIs implement standalone layers and blocks:

```text
Conv → ReLU → Conv → ReLU → … → MaxPool
```

Pooling uses one 18-word CRF program, keeps spatial comparisons local to the
PIM, and needs no halo fill or partial-result alignment. Its paired indexing
uses GRF1–7 and GRF9–15; results occupy columns 1–7 and 17–23. The output is
locally packed, not globally rearranged into the next convolution's layout.
For logical 28×28, readback returns 14×14 even though pooling also processes
storage-only rows.

`executeVggBlock()` composes `executeConvLayer()` and `executeMaxPool()`.
Descriptors track logical/storage dimensions, row allocations, and scratch
bounds. No alternate block-specific operator implementation is maintained.
See the [kernel reference](KERNEL_REFERENCE.md) for C++ examples and memory
lifetime rules.

## Building and running

Run commands from this directory, not the enclosing gem5 repository:

```bash
cd PIMSimulator-NoM
conda env create --name pimsim -f conda_env.yml
conda activate pimsim
```

The intended environment is Linux with a C++17 compiler, Python/NumPy, SCons,
GoogleTest, and pthreads. The supplied Conda export is Linux-specific and has
pinned builds and a developer-specific prefix; it is not a portable macOS
specification. GoogleTest paths come from `CONDA_PREFIX`.

### Functional simulation

```bash
scons NO_STORAGE=0 NO_LIBRARY=1
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMKernelFixture.conv
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMKernelFixture.maxpool
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMKernelFixture.vgg_block
```

Default convolution and pooling inputs are 64×224×224. The default block has
two 64→64 convolutions and produces 64×112×112 after pooling. Default `.npy`
datasets are included; regenerate them or create custom references with
[data/conv/gen_sweep_data.py](data/conv/gen_sweep_data.py),
[data/maxpool/gen_maxpool.py](data/maxpool/gen_maxpool.py), and
[data/vgg/gen_vgg_block.py](data/vgg/gen_vgg_block.py).

The independent references use FP32 convolution accumulation with FP16 stage
outputs. Dense convolution tests allow FP16 arithmetic differences; pooling
is also checked exactly against the actual final convolution output. See the
[kernel validation details](KERNEL_REFERENCE.md#recorded-block-validation).

### Performance simulation

```bash
scons NO_STORAGE=1 NO_LIBRARY=1
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMProjectBench.conv
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMProjectBench.maxpool
env -u PIM_CONV_NOM ./sim --gtest_filter=PIMProjectBench.vgg_block \
  --gtest_output=xml:vgg_performance.xml
```

`NO_STORAGE=1` retains the timed transaction schedule without requiring
numerical arrays. It does not validate numerical correctness. Both build modes
produce the same `./sim`, so rebuild when switching modes. `NO_LIBRARY=1` skips
libraries; omit it to also build the default `libdramsim/` targets. SCons defaults
to 32 jobs.

Standalone convolution/pooling timing assumes resident input and excludes
upload/readback. **Block timing includes one input write, the entire block,
and one final pooled-output read.** Detailed operation counts are in the XML.

### Selecting a workload

| Test | Configuration |
|---|---|
| Convolution | `PIM_CONV_D/H/W`, `PIM_CONV_COUT` (defaults to input depth), `PIM_CONV_K=3`; `PIM_CONV_DATA_DIR` for functional references |
| Max pooling | Functional shape comes from `PIM_POOL_DATA_DIR` (default `data/maxpool`); timing uses `PIM_POOL_D/H/W` and `PIM_POOL_INPUT_ROW` (default 7) |
| VGG block | Functional manifest from `PIM_VGG_DATA_DIR` (default `data/vgg`); timing uses that override if supplied, otherwise `PIM_VGG_CHANNELS=64,64,64`, `PIM_VGG_H/W=224`, `PIM_VGG_INPUT_ROW=0` |
| Hardware | `PIM_SYSTEM_CONFIG` overrides `system_hbm_64ch.ini`; match hardware between functional and performance cases |

Generate a block-4 reference and test it on one channel:

```bash
python3 data/vgg/gen_vgg_block.py --channels 256 512 512 \
  --height 28 --width 28 --directory data/vgg/block4
scons NO_STORAGE=0 NO_LIBRARY=1
env -u PIM_CONV_NOM PIM_SYSTEM_CONFIG=system_hbm_1ch.ini \
  PIM_VGG_DATA_DIR=data/vgg/block4 ./sim --gtest_filter=PIMKernelFixture.vgg_block
```

Use `./sim --gtest_list_tests` to inspect available tests. The legacy
`PIMBenchFixture.conv` compares against an unfinished non-PIM memory-traffic
baseline and asserts a speedup threshold. It is **not a CPU/GPU baseline**;
use `PIMProjectBench` for project timing. An unfiltered upstream test run is not
a validated workflow for this modified architecture.

## Performance experiments

### VGG-style block sweeps

Preview the primary workloads, then validate and time matching cases:

```bash
python3 run_vgg_block_sweep.py --list --suite models
python3 run_vgg_block_sweep.py --mode functional --suite models \
  --output-dir logs/vgg_models_functional --stop-on-error
python3 run_vgg_block_sweep.py --mode performance --suite models \
  --functional-summary logs/vgg_models_functional/summary.json \
  --output-dir logs/vgg_models_performance --stop-on-error
```

The scripts select the required storage mode and rebuild automatically. Use a
new output directory per run. `--functional-summary` requires matching passed
cases; omitting it records `functional_validation: not_checked`.

| Suite | Cases | Contents |
|---|---:|---|
| `models` | 12 | Seven canonical block shapes and five explicitly adapted “fake” variants |
| `synthetic` | 14 | Depth-scaling cases, including 448×448, and the five adapted variants |
| `all` | 21 | Deduplicated union of both suites |

The primary set covers 2/3/4-convolution blocks at 224×224, 112×112, 56×56,
and 28×28. Canonical block 2 is shared by VGG13/16/19. The 224×224 cases
substitute 64 input channels for the unsupported canonical 3; three/four-layer
block 2 variants are also adapted. Canonical block 3 and block 4 have 2/3/4
convolutions. These are synthetic, bias-free block workloads, not complete
trained models.

Select only block 4 by adding
`--case-id model_b4_n2 model_b4_n3 model_b4_n4`. Running `models` and `synthetic`
separately repeats the five adapted cases. The [VGG sweep guide](VGG_BLOCK_SWEEPS.md)
contains the exact catalog, custom JSON format, and block-4 commands.

### Single-convolution sweeps

```bash
python3 run_conv_functional_sweep.py \
  --output-dir logs/conv_functional --stop-on-error
python3 run_conv_performance_sweep.py \
  --functional-summary logs/conv_functional/summary.json \
  --output-dir logs/conv_performance --stop-on-error
```

Both scripts share a nine-case matrix and run without NoM. `--list` previews
cases; custom `--cases` files contain five integers per non-comment line:
`configured_channels input_depth height width output_depth`. Functional runs
generate per-case references; performance runs need no numerical `.npy` files.
The scripts write isolated configuration copies rather than changing the tracked
INI. `--no-build --sim /path/to/sim` reuses an executable of the required mode.

### Collect and interpret results

Block sweeps save `summary.csv`, `summary.json`, case manifests, configuration
copies, build/simulation logs, GoogleTest XML, and simulator revision/hash.
Convolution-only sweeps save JSON summaries and per-case logs/XML. Failures
remain recorded; a case appearing in the catalog is not proof it was validated.

| Block metric | Meaning |
|---|---|
| `input_write_cycles` | One logical activation upload |
| `block_execution_cycles` / `pim_cycles` | Kernel setup, convolution/ReLU, rearrangement, weight streaming, padding work, and pooling |
| `output_read_cycles` | One logical pooled-output readback |
| `total_cycles` | Sum of the three drained phases |
| `*_host_request_read/write_count` | All accepted host-issued requests, including PIM triggers and control |
| `*_host_data_read/write_count` | Data-transfer subset, including weights, halo/alignment, zeros, upload/readback |

Counts represent 32-byte bursts in the supplied configuration. Data counts
are a subset of request counts, not an additional category. Do not interpret
every trigger as an activation transfer. `elapsed_seconds` is simulator host
runtime, not architectural latency. With the supplied `tCK=1 ns`, convert cycles
to milliseconds as `cycles / 1e6`; retain the configuration with the result.

Raw latency is distinct from the ideal batch normalization
`cycles / (64 / configured_channels)`. The latter assumes independent replicas
on disjoint channel groups; concurrent replicas and shared host-bandwidth
contention are not simulated. Earlier 16/8 and 4/2 channel-group results remain
historical configurations, not corrected 8/8 and 2/2 measurements.

The [VGG sweep guide](VGG_BLOCK_SWEEPS.md#interpreting-the-output) defines all
traffic tags and normalization fields. Recorded development checks and timing
examples are in [KERNEL_REFERENCE.md](KERNEL_REFERENCE.md); they are not a final
benchmark leaderboard. The legacy `run_conv_pimbench_sweep.sh` retains its
historical channel counts and NoM comparisons and is separate from this workflow.

## Current scope and future work

Implemented blocks keep consecutive convolutions resident and finish with max
pooling. The pooled layout is terminal: preparing it for another convolution
block, full-network inference, 14×14 convolution, and three-channel input remain
future work. General graph allocation, broader shapes/operators, and eliminating
the final convolution materialization through convolution/pooling fusion are
not implemented.

The timing model has no separately validated comparator/reduction pipeline,
synthesized register-port cost, or fully modeled NoM bus contention. Numerical
coverage and upstream-benchmark compatibility are workload-specific. CPU, GPU,
and PIMeval baseline code/results are maintained separately; the unfinished
legacy non-PIM convolution path does not replace those baselines.

## Authors and licensing

**Kavish Ranawella and Ersin Cukurtas**
High-Performance Low-Power (HPLP) Laboratory
Department of Electrical and Computer Engineering
University of Virginia

The existing [Samsung PIMSimulator license](LICENSE-PIMSimulator) and [DRAMSim2 license](LICENSE-DRAMSIM2) remain applicable to their respective code. The Samsung license restricts use to non-commercial, personal or academic research purposes; consult the license text for its terms. Original copyright notices and [upstream documentation](README_original.md) are retained.
