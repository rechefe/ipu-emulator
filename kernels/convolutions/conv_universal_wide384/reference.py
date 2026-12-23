"""conv_universal_wide384's golden: the family's shared conv2d at stride 1 and
padding 1, without a bias or an activation (the kernel takes only ``x`` and
``w``)."""

from ipu_kernels.reference.ops import conv2d


def reference(x, w, **params):
    """``conv2d(x, w, stride 1, padding 1)``."""
    return conv2d(x, w, None, stride=1, padding=1)
