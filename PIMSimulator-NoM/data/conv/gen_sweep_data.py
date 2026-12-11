"""Generate deterministic dense Conv3x3+ReLU references for functional sweeps."""
import argparse
from pathlib import Path

import numpy as np


def generate(depth, height, width, outputs, seed, directory):
    rng = np.random.default_rng(seed)
    # Keep FP16 accumulation error small without suppressing negative inputs.
    activation = (rng.standard_normal((depth, height, width)) * 0.125).astype(np.float16)
    weights = (rng.standard_normal((outputs, depth, 3, 3)) * 0.125).astype(np.float16)
    padded = np.pad(activation.astype(np.float32), ((0, 0), (1, 1), (1, 1)))
    reference = np.zeros((outputs, height, width), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            reference += np.einsum(
                'oc,chw->ohw', weights[:, :, ky, kx].astype(np.float32),
                padded[:, ky:ky + height, kx:kx + width], optimize=True)
    reference = np.maximum(reference, 0).astype(np.float16)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / 'input.npy', activation)
    np.save(directory / 'weight.npy', weights)
    np.save(directory / 'output.npy', reference)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('depth', 'height', 'width', 'outputs'):
        parser.add_argument('--' + name, type=int, required=True)
    parser.add_argument('--seed', type=int, default=1113)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    if min(args.depth, args.height, args.width, args.outputs) <= 0:
        parser.error('dimensions must be positive')
    generate(args.depth, args.height, args.width, args.outputs, args.seed, args.directory)
