"""Generate FP16 CHW inputs and exact 2x2/stride-2 max-pooling references."""
import argparse
import json
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_reference import conv_relu_reference, maxpool_reference


def generate(depth, height, width, seed, directory, relu_input=False):
    if min(depth, height, width) <= 0 or height % 2 or width % 2:
        raise ValueError('Positive dimensions and even height/width are required')
    rng = np.random.default_rng(seed)
    activation = rng.standard_normal((depth, height, width)).astype(np.float16)
    if relu_input:
        activation = np.maximum(activation, np.float16(0))
    # Axes are C, output_y, window_y, output_x, window_x. No padding or ReLU
    # belongs to pooling itself. MAX only selects existing FP16 values.
    reference = maxpool_reference(activation)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / 'input.npy', np.ascontiguousarray(activation))
    np.save(directory / 'output.npy', np.ascontiguousarray(reference))
    metadata = dict(input_shape=list(activation.shape), output_shape=list(reference.shape),
                    dtype='float16', layout='CHW', kernel=[2, 2], stride=[2, 2],
                    padding=0, seed=seed, relu_input=relu_input)
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Input: {activation.shape}; output: {reference.shape}; dtype: float16; directory: {directory}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth', type=int, default=64)
    parser.add_argument('--height', type=int, default=224)
    parser.add_argument('--width', type=int, default=224)
    parser.add_argument('--seed', type=int, default=1113)
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--relu-input', action='store_true', help='Generate nonnegative input as produced by Conv+ReLU')
    args = parser.parse_args()
    try:
        generate(args.depth, args.height, args.width, args.seed, args.directory, args.relu_input)
    except ValueError as error:
        parser.error(str(error))
