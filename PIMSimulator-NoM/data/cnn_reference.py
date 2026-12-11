"""Shared finite-valued FP16 CNN references, independent of PIM layout/schedule."""
import numpy as np


def conv_relu_reference(activation, weights):
    depth, height, width = activation.shape
    if weights.ndim != 4 or weights.shape[1:] != (depth, 3, 3):
        raise ValueError('Expected matching 3x3 convolution weights')
    padded = np.pad(activation.astype(np.float32), ((0, 0), (1, 1), (1, 1)))
    reference = np.zeros((weights.shape[0], height, width), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            reference += np.einsum(
                'oc,chw->ohw', weights[:, :, ky, kx].astype(np.float32),
                padded[:, ky:ky + height, kx:kx + width], optimize=True)
    return np.maximum(reference, 0).astype(np.float16)


def maxpool_reference(activation):
    depth, height, width = activation.shape
    if min(depth, height, width) <= 0 or height % 2 or width % 2:
        raise ValueError('Positive CHW dimensions and even spatial dimensions are required')
    return activation.reshape(depth, height // 2, 2, width // 2, 2).max(axis=(2, 4))
