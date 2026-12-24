"""The golden of the 3x3 stride-1 pad-1 ReLU convolution: the family's shared
conv2d, with the geometry the kernel fixes (its parameters are the schema's
``kh``, ``sh``, ``ph``, ``act``, which the shared op does not read)."""

from ipu_kernels.reference.ops import conv2d


def reference(x, w, b, **params):
    """``relu(conv2d(x, w, stride 1, padding 1) + b)``."""
    return conv2d(x, w, b, stride=1, padding=1, apply_relu=True)
