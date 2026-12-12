# VGG block sweeps for the project report

Run from `PIMSimulator-NoM` in the simulator environment (Python with NumPy,
SCons and the existing C++ dependencies). These are standalone resident blocks,
using the project's bias-free Conv3x3 + ReLU implementation followed by 2x2
max pooling. They do not simulate trained accuracy or an entire VGG network.

The canonical shapes follow the [Torchvision VGG configurations](https://github.com/pytorch/vision/blob/main/torchvision/models/vgg.py).
Identical shapes shared by models run once; `models` in the result identifies
all matching model/block occurrences.

| Workload | H/W | Channel sequence | Configured channels |
|---|---:|---|---:|
| Fake block 1 (adapted VGG13/16/19) | 224 | 64→64→64 | 64 |
| Fake block 1, 3 convolutions | 224 | 64→64→64→64 | 64 |
| Fake block 1, 4 convolutions | 224 | 64→64→64→64→64 | 64 |
| VGG13/16/19 block 2 | 112 | 64→128→128 | 8 |
| Fake block 2, 3 convolutions | 112 | 64→128→128→128 | 8 |
| Fake block 2, 4 convolutions | 112 | 64→128→128→128→128 | 8 |
| VGG13 block 3 | 56 | 128→256→256 | 2 |
| VGG16 block 3 | 56 | 128→256→256→256 | 2 |
| VGG19 block 3 | 56 | 128→256→256→256→256 | 2 |
| VGG13 block 4 | 28 | 256→512→512 | 1 |
| VGG16 block 4 | 28 | 256→512→512→512 | 1 |
| VGG19 block 4 | 28 | 256→512→512→512→512 | 1 |

Canonical block 1 is excluded because input depth 3 is unsupported. Its explicitly
labeled **fake block 1** changes input depth to 64, with two, three or four
convolutions and terminal pooling. All variants are included in both suites
and each runs only once in `all`.
`adapted_from` records the three model associations without marking it as an
exact canonical shape. Block 4 at 28x28 uses the storage-padding path below.
Block 5 at 14x14 still fails the width constraint. `model_coverage.json` lists all 15 model/block
occurrences, support reasons, and the adapted block-1 replacement.

Block 2 is identical in all three networks: 64→128→128 at 112x112,
followed by pooling. Their convolution counts per block are 2/2/2/2/2
(VGG13), 2/2/3/3/3 (VGG16), and 2/2/4/4/4 (VGG19). Thus differences
start at block 3; block 2 is simulated once with all three model labels.
Fake block 2 additionally uses three and four convolutions while retaining
its 64→128 transition and 112x112 spatial shape. Those variants are included
in both suites with adaptation labels, rather than canonical model matches.

The synthetic suite contains the Cartesian product of two, three and four
convolutions with these constant-depth settings:

| H/W | Input and every convolution's output depth | Configured channels |
|---:|---:|---:|
| 448 | 64 | 64 |
| 224 | 64 | 64 |
| 112 | 128 | 8 |
| 56 | 256 | 2 |

This isolates the effect of block depth within each spatial/channel setting.
The 448x448 cases are explicitly synthetic and have no canonical model association.
There are 21 distinct workloads in `all`: seven canonical shapes, five fake
block variants, and nine other synthetic cases. The synthetic suite has
fourteen workloads: the twelve constant-depth cases above plus the two
fake block 2 variants. Its 224x224 cases use the fake block 1 labels.
Model-shaped blocks retain their real channel transitions. All cases include
terminal pooling. Unsupported shapes are documented rather than resized.

Default channel groups now match the active placement at 112x112 (8/8) and
56x56 (2/2), giving ideal replica factors of 8 and 32 on 64 channels.
The 224x224 and 448x448 groups remain 64 channels. The earlier 16/8 and 4/2
configurations remain valid historical measurements, but their cycle counts
must not be relabeled as results for these smaller groups: control overhead
can change. Rerun performance in a new output directory. Matching functional
summaries must also use the new channel counts; case identity includes channels.
Custom manifests retain the channel counts explicitly supplied by the user.

### Logical 28x28 block 4 with storage padding

Block 4 keeps the logical shape at 28x28 while allocating 32x28 spatial
storage, using one configured/active channel and eight rows per PIM. Each
convolution uses the existing 32x28 execution schedule. Before every convolution,
the four storage-only rows are zeroed through normal host writes so generated
values outside the logical boundary cannot leak into the next convolution.
No intermediate host activation download/reload or separate convolution
implementation is introduced. This padded path is non-NoM only.

The existing pooling kernel processes physical row pairs; extra pooled rows
are discarded during readback. The returned logical output is always
512x14x14 for canonical block 4, not 512x16x14. Only logical input/output data
is uploaded/read back. Padding-zero writes are included in block execution
cycles and host data-write counts under the `CONV_PADDING_ZERO` tag.

`storage_height=32` and `padding_rows=4` describe the allocation.
`convolution_macs` counts logical dense MACs, while
`executed_convolution_macs` includes work on the storage rows (32/28 as much
convolution work). Kernel setup, padding writes and physical pooling are
included in timing; no ideal padding-free latency is substituted. The ideal
replica factor is 64, with the same unmodeled concurrent host-bandwidth limits
as the other replica estimates. Feeding pooled output into block 5 remains
future work; this change does not add 14x14 convolution support.

## Commands

Preview all workloads, without building or simulating:

```bash
python3 run_vgg_block_sweep.py --list
```

Validate all selected workloads first, then measure those exact cases:

```bash
python3 run_vgg_block_sweep.py --mode functional --suite all \
  --output-dir logs/vgg_functional_report --stop-on-error
python3 run_vgg_block_sweep.py --mode performance --suite all \
  --functional-summary logs/vgg_functional_report/summary.json \
  --output-dir logs/vgg_performance_report --stop-on-error
```

The first command explicitly builds `NO_STORAGE=0`; the second explicitly
builds `NO_STORAGE=1`. Both build with `NO_LIBRARY=1`. NoM and inherited VGG,
convolution, GoogleTest and system-config environment overrides are removed.
The simulator's test guards reject using the wrong storage mode even with
`--no-build`. Performance cases without `--functional-summary` are allowed,
but labeled `not_checked`; use the validated workflow for report results.

Use `--suite models` for the seven distinct supported model shapes plus the five
fake block variants, or `--suite synthetic` for the fourteen synthetic/adapted cases. Functional sweeps create
full per-stage NumPy reference files and can take substantial time and disk
space; performance sweeps need no activation/weight `.npy` files. Every case
runs sequentially; no full sweep was launched during script development.

Run just the new block-4 cases (same selection works in functional mode):

```bash
python3 run_vgg_block_sweep.py --mode performance --suite models \
  --case-id model_b4_n2 model_b4_n3 model_b4_n4 \
  --output-dir logs/vgg_block4_performance --stop-on-error
```

For one default-depth correctness check, generate actual block-4 references:

```bash
python3 data/vgg/gen_vgg_block.py --channels 256 512 512 \
  --height 28 --width 28 --directory data/vgg/block4
scons NO_STORAGE=0 NO_LIBRARY=1
env -u PIM_CONV_NOM PIM_SYSTEM_CONFIG=system_hbm_1ch.ini \
  PIM_VGG_DATA_DIR=data/vgg/block4 ./sim --gtest_filter=PIMKernelFixture.vgg_block
```

An output directory must be new. Results are checkpointed after each case;
`--stop-on-error` stops at the first failure. Re-run a selected subset in a new
directory using a custom case list. Preserve any failed rows in the report
rather than treating them as zero-cycle results.

Custom JSON lists allow arbitrary supported blocks, including channel changes:

```json
[
  {
    "id": "custom_depth3",
    "category": "synthetic",
    "channels": 2,
    "height": 56,
    "width": 56,
    "channel_sequence": [64, 128, 64, 128]
  }
]
```

```bash
python3 run_vgg_block_sweep.py --mode functional --cases my_blocks.json \
  --output-dir logs/custom_functional
python3 run_vgg_block_sweep.py --mode performance --cases my_blocks.json \
  --functional-summary logs/custom_functional/summary.json \
  --output-dir logs/custom_performance
```

## Interpreting the output

Each run writes `summary.csv`, `summary.json`, the selected `cases.json`,
`model_coverage.json`, build log, run metadata (revision and simulator hash),
and per-case configuration, simulation log and GoogleTest XML. Functional
runs also retain the generated input, weights, stage outputs and seed.

- `input_write_cycles` measures one full activation upload in the existing
  convolution layout. `block_execution_cycles` measures all kernel setup,
  convolution/ReLU stages, halo/alignment transfers and terminal pooling.
  `output_read_cycles` measures one full pooled-output readback.
- `total_cycles` is their sum: input write → block → output read. Each phase
  drains all pending transactions before the next starts. Input writes can
  affect initial DRAM state, so the block component may differ from older
  benchmarks that assumed resident input without simulating its upload.
- `pim_cycles` remains an alias for `block_execution_cycles` for compatibility.
  All cycle metrics are simulator cycles, not host wall time or CPU/GPU speedup.
- `elapsed_seconds` is host execution time (including generation in functional
  mode), useful for planning runs, not for architectural speedup claims.
- `replicas_on_64_channels = 64 / configured_channels` assumes independent
  samples running simultaneously on disjoint channel groups. It is an ideal
  batch-capacity interpretation, not a simulation of concurrent replicas.
- `amortized_cycles_per_sample_64ch = pim_cycles / replicas_on_64_channels`
  represents this ideal throughput normalization. Keep raw latency alongside
  it. Do not label the normalized number as single-sample latency.
- `amortized_total_cycles_per_sample_64ch` normalizes `total_cycles` by the same
  replica count. It makes the same ideal independent-replica assumption,
  including transfers; shared host bandwidth contention is not modeled.
- `active_channels` and `channel_utilization` retain the effect of idle
  channels within each configured group. Do not additionally divide by the
  active-channel fraction: that would assume a packing scheme not simulated.
- `convolution_macs` counts dense 3x3 MACs, including padded positions; it
  excludes ReLU and pooling operations. One MAC is one multiply-accumulate.
- No internal convolution-subphase timing or separate pooling contribution is
  inferred from the combined block-execution measurement.

### Host traffic counts

Each of `input`, `block`, `output`, and `total` has these counter suffixes:

- `_host_request_read_count` and `_host_request_write_count`: all accepted
  read/write requests submitted through the memory-system API. This includes
  ordinary host data transfers, register/control programming, and PIM-trigger
  requests. Count each request once, even if it waits in a queue. Barriers,
  DRAM ACT/PRE/refresh commands and internal per-bank PIM operations are excluded.
- `_host_data_read_count` and `_host_data_write_count`: the data-transfer
  subset, identified by existing operation tags: `CONV_INPUT`, `POOL_OUTPUT`,
  `CONV_PADDING_ZERO`, `HALO_FILL_*`, `ALIGN_PARTIAL_RESULTS_*`, and `WRIO_TO_GRF_`. These include
  host-mediated rearrangement reads/writes, boundary-zero writes, and repeated
  weight streaming into PIM registers. Control programming and PIM computation
  triggers are excluded from this subset.
- `_tag_<operation>_read_count` and `_tag_<operation>_write_count`: the detailed
  accepted-request breakdown. This allows auditing or regrouping the categories.

Counts are burst transactions, not scalar FP16 values. `transaction_bytes`
records the configured host burst size (32 bytes in this setup). Do not treat
PIM-trigger requests as transferring that amount of activation data or multiply
them by the number of banks. The input write count equals `Cin*H*W/16`; the
output read count equals `Cout*(H/2)*(W/2)/16`. No intermediate validation
readbacks are part of performance timing or counts.

The sweep requires timing schema 2 and checks phase cycle/count sums. Rebuild
an older simulator rather than mixing old block-only output with these results.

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

For the report, show canonical model-shape latency separately from synthetic
scaling. Compare depth 2/3/4 within each synthetic size, and report configured
channels, active channels, raw cycles and ideal batch-normalized cycles. These
are isolated blocks; adding their times does not establish full-network
latency because pooled-output repacking between blocks remains future work.
