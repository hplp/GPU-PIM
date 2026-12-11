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
| VGG13/16/19 block 2 | 112 | 64→128→128 | 16 |
| Fake block 2, 3 convolutions | 112 | 64→128→128→128 | 16 |
| Fake block 2, 4 convolutions | 112 | 64→128→128→128→128 | 16 |
| VGG13 block 3 | 56 | 128→256→256 | 4 |
| VGG16 block 3 | 56 | 128→256→256→256 | 4 |
| VGG19 block 3 | 56 | 128→256→256→256→256 | 4 |

Canonical block 1 is excluded because input depth 3 is unsupported. Its explicitly
labeled **fake block 1** changes input depth to 64, with two, three or four
convolutions and terminal pooling. All variants are included in both suites
and each runs only once in `all`.
`adapted_from` records the three model associations without marking it as an
exact canonical shape. Block 4 at 28x28
cannot form the required complete even-row channel stripes, and block 5 at
14x14 fails the width constraint. `model_coverage.json` lists all 15 model/block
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
| 112 | 128 | 16 |
| 56 | 256 | 4 |

This isolates the effect of block depth within each spatial/channel setting.
The 448x448 cases are explicitly synthetic and have no canonical model association.
There are 18 distinct workloads in `all`: four canonical shapes, five fake
block variants, and nine other synthetic cases. The synthetic suite has
fourteen workloads: the twelve constant-depth cases above plus the two
fake block 2 variants. Its 224x224 cases use the fake block 1 labels.
Model-shaped blocks retain their real channel transitions. All cases include
terminal pooling. Unsupported shapes are documented rather than resized.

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

Use `--suite models` for the four distinct supported model shapes plus the five
fake block variants, or `--suite synthetic` for the fourteen synthetic/adapted cases. Functional sweeps create
full per-stage NumPy reference files and can take substantial time and disk
space; performance sweeps need no activation/weight `.npy` files. Every case
runs sequentially; no full sweep was launched during script development.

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
    "channels": 4,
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

- `pim_cycles` is simulated latency for one resident block, including all kernel
  setup, convolution/ReLU stages and terminal pooling. Host input upload and
  final readback are excluded. It is not host wall time or a CPU/GPU speedup.
- `elapsed_seconds` is host execution time (including generation in functional
  mode), useful for planning runs, not for architectural speedup claims.
- `replicas_on_64_channels = 64 / configured_channels` assumes independent
  samples running simultaneously on disjoint channel groups. It is an ideal
  batch-capacity interpretation, not a simulation of concurrent replicas.
- `amortized_cycles_per_sample_64ch = pim_cycles / replicas_on_64_channels`
  represents this ideal throughput normalization. Keep raw latency alongside
  it. Do not label the normalized number as single-sample latency.
- `active_channels` and `channel_utilization` retain the effect of idle
  channels within each configured group. Do not additionally divide by the
  active-channel fraction: that would assume a packing scheme not simulated.
- `convolution_macs` counts dense 3x3 MACs, including padded positions; it
  excludes ReLU and pooling operations. One MAC is one multiply-accumulate.
- No per-phase timing or separate pooling contribution is inferred from the
  combined block measurement.

For the report, show canonical model-shape latency separately from synthetic
scaling. Compare depth 2/3/4 within each synthetic size, and report configured
channels, active channels, raw cycles and ideal batch-normalized cycles. These
are isolated blocks; adding their times does not establish full-network
latency because pooled-output repacking between blocks remains future work.
