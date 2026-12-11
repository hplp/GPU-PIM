"""Generate a configurable Conv+ReLU sequence followed by 2x2 max pooling."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_reference import conv_relu_reference, maxpool_reference


def generate(channels, height, width, seed, directory):
    if len(channels) < 2 or min(channels) <= 0 or min(height, width) <= 0 or height % 2 or width % 2:
        raise ValueError('Provide input/output channels for at least one convolution and positive even H/W')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    activation = (rng.standard_normal((channels[0], height, width)) * 0.125).astype(np.float16)
    np.save(directory / 'input.npy', activation)
    for i, (inputs, outputs) in enumerate(zip(channels, channels[1:])):
        # Fan-in scaling keeps deep synthetic blocks numerically well-conditioned.
        weight = (rng.standard_normal((outputs, inputs, 3, 3)) * np.sqrt(2 / (9 * inputs))).astype(np.float16)
        activation = conv_relu_reference(activation, weight)
        np.save(directory / f'weight_{i}.npy', weight)
        np.save(directory / f'conv_{i}_output.npy', activation)
    pooled = maxpool_reference(activation)
    np.save(directory / 'output.npy', np.ascontiguousarray(pooled))
    (directory / 'block.txt').write_text(
        f'{channels[0]} {height} {width} {len(channels)-1}\n' + ' '.join(map(str, channels[1:])) + '\n')
    metadata = dict(channels=channels, height=height, width=width, convolutions=len(channels)-1,
                    seed=seed, dtype='float16', layout='CHW', bias=False,
                    convolution=dict(kernel=3, stride=1, padding=1, relu=True),
                    pooling=dict(kernel=2, stride=2, padding=0), output_shape=list(pooled.shape),
                    reference='FP32 convolution accumulation, FP16 after each Conv+ReLU; exact finite max pooling')
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'VGG-style block: channels={channels}, H={height}, W={width}; output={pooled.shape}; {directory}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--channels', type=int, nargs='+', default=[64, 64, 64], help='Input channels, then output channels of each convolution')
    parser.add_argument('--height', type=int, default=224)
    parser.add_argument('--width', type=int, default=224)
    parser.add_argument('--seed', type=int, default=1113)
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        generate(args.channels, args.height, args.width, args.seed, args.directory)
    except ValueError as error:
        parser.error(str(error))
