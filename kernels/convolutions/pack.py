"""The convolutions' pack transforms (E07-16), shared by the family's kernels.

The tiled kernels (``conv1x1``, ``conv3x3_relu``, ``conv3x3_relu_cin1``) read
the old harness's tiled fixture layout, now laid out one tensor at a time:

* ``tiled_guard``, ``halo_tiled_guard``, ``halo_tiled``: the input,
  ``(channels, height, width)`` cut into tiles of ``128 - 2*halo`` columns,
  one 128-lane row per (channel, padded row, tile); lane ``j`` of tile ``t``
  is column ``t*(128 - 2*halo) + j - halo``, zero outside the image, and
  ``halo`` all-zero rows above and below each channel. ``guard`` adds one
  all-zero channel plane: the plane the pipelined channel loop prefetches
  past the last channel. It belongs to the input's region because the program
  never reads its base.
* ``halo_tiled_output``: the 3x3 kernels' output, one row per (channel, row,
  tile) with lanes 0..125 holding columns ``t*126 .. t*126 + 125``; the other
  two lanes are dropped on unpack.
* ``conv_weight_groups``: ``(out, in, k, k)`` weights, ``ceil(in / g)`` rows
  per output channel with ``g = 128 // k**2`` input channels a row (128 for
  1x1, 14 for 3x3): row ``o*G + gi`` holds ``w[o, gi*g:(gi+1)*g].ravel()``.
* ``lane0_rows``: ``(n,)`` as n rows, value ``i`` in lane 0 of row ``i``
  (the bias rows).

``conv_first_layer`` stores its input and output row-interleaved by channel
(``row_interleaved``: ``(c, h, w)`` stored as ``(h, c, w)`` row-major).

The 1x1 output is the row-major default: ``ceil(width / 128)`` rows per
(channel, row), as ``tiled_guard`` without the guard plane.

The universal 3x3 kernels (``conv_universal_tpl``, E07-17) pad the image to
their ``[derived] rows`` x ``cols`` and chunk-interleave it (``chunked_guard``
for the input, with its headroom rows; ``chunked`` for the output), and pack
each filter's weights and bias into 28-channel super-blocks
(``fpb28_filters``). The pointwise and depthwise templates (E07-18) reuse
``chunked``, ``chunked_guard`` and ``conv_weight_groups``, and add
``pass0_bias`` (the pointwise bias rows) and ``depthwise_filters``.

``conv_universal_wide384`` (E07-19) stores its input and output
``row_interleaved`` and its weights ``conv_weight_groups`` (14 input channels a
row). The stride-2 depthwise kernels' outputs are ``chunk_interleaved``
(``ipu_kernels.pack``), but ``depthwise_conv_stride2_16``'s, two 8x8 channels a
row (``channel_pairs``).

The token-major kernels' P64 (``conv2d_tm_c64``, ``conv2d_tm_c64b``,
``conv2d_tm_c3``, ``conv1x1_tm_c64``, ``dwconv2d_tm_c64``, ``conv2d_tm_agg``)
is one transform, :class:`Pixels64`, with its variants as parameters: a
pixel-major image ``[h, w, c]`` with ``c <= 64`` two horizontally adjacent
pixels a row, row ``h * w2 + w // 2``, lanes ``64 (w % 2) + ch``, ``w2 =
ceil(w / 2)``; an odd width leaves each image row's last upper half a pad
pixel. A wider image (``c > 64``), or a plan whose ``flag`` parameter is 0,
is one pixel a row (conv2d_tm's layout).

* ``pixels64``: the pad pixel zero (x, r and y of the P64 kernels).
* ``pixels64_pad_junk``: the pad pixel ``PAD_JUNK``, what an upstream kernel
  may leave there (``dwconv2d_tm_c64``, which must never weight it).
* ``pixels_y_p64``: P64 only when the plan's ``y_p64`` is set
  (``conv2d_tm_agg``'s r and y).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ipu_harness.params import CasePlan
from ipu_isa.geometry import LANES
from ipu_kernels.pack import chunk_interleaved

Array = Any


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


class HaloTiled:
    """``(channels, height, width)`` as halo tiles, optionally with a guard plane."""

    def __init__(self, halo: int, guard: bool) -> None:
        self.halo = halo
        self.guard = guard
        self.columns = LANES - 2 * halo

    def _dims(self, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        if len(shape) != 3:
            raise ValueError(f"halo tiles lay out (channels, height, width), not {shape}")
        c, h, w = shape
        return c, h, w, _ceil(w, self.columns)

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """``(channels + guard) * (height + 2*halo) * tiles`` rows.

        Raises:
            ValueError: Not three dimensions.
        """
        c, h, _, tiles = self._dims(shape)
        return (c + int(self.guard)) * (h + 2 * self.halo) * tiles

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` as ``(rows, 128)``: tiles, halo rows and the guard plane zero-filled."""
        c, h, w, tiles = self._dims(a.shape)
        packed = np.zeros((c + int(self.guard), h + 2 * self.halo, tiles, LANES), dtype=np.float64)
        for tile in range(tiles):
            source = np.arange(LANES) + tile * self.columns - self.halo
            valid = (source >= 0) & (source < w)
            packed[:c, self.halo : self.halo + h, tile, valid] = a[:, :, source[valid]]
        return packed.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """The ``shape`` tensor ``r`` holds (inverse of :meth:`to_rows`)."""
        c, h, w, tiles = self._dims(shape)
        t = r.reshape(c + int(self.guard), h + 2 * self.halo, tiles, LANES)
        t = t[:c, self.halo : self.halo + h, :, self.halo : self.halo + self.columns]
        return t.reshape(c, h, -1)[..., :w]


class HaloTiledOutput:
    """``(channels, height, width)`` output of halo-tiled kernels: one row per
    (channel, row, tile), the tile's ``128 - 2*halo`` output columns in lanes
    ``0 .. 127 - 2*halo``; the last ``2*halo`` lanes (what the taps past the
    tile leave there) are dropped on unpack."""

    def __init__(self, halo: int) -> None:
        self.columns = LANES - 2 * halo

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """One row per (channel, row, tile)."""
        c, h, w = shape
        return c * h * _ceil(w, self.columns)

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` as ``(rows, 128)``, the lanes past the columns zero."""
        c, h, w = a.shape
        tiles = _ceil(w, self.columns)
        wide = np.zeros((c, h, tiles * self.columns), dtype=np.float64)
        wide[..., :w] = a
        rows = np.zeros((c, h, tiles, LANES), dtype=np.float64)
        rows[..., : self.columns] = wide.reshape(c, h, tiles, self.columns)
        return rows.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """The ``shape`` tensor ``r`` holds; the lanes past the columns are dropped."""
        c, h, w = shape
        tiles = _ceil(w, self.columns)
        return r.reshape(c, h, tiles, LANES)[..., : self.columns].reshape(c, h, -1)[..., :w]


class ConvWeightGroups:
    """``(out, in, k, k)`` weights in groups of ``128 // k**2`` input channels a row."""

    @staticmethod
    def _group(shape: tuple[int, ...]) -> int:
        if len(shape) != 4 or shape[2] != shape[3]:
            raise ValueError(f"conv_weight_groups lays out (out, in, k, k), not {shape}")
        return LANES // (shape[2] * shape[3])

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """``ceil(in / g)`` rows per output channel.

        Raises:
            ValueError: Not ``(out, in, k, k)``.
        """
        return shape[0] * _ceil(shape[1], self._group(shape))

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` as ``(rows, 128)``, each group's ``g * k * k`` weights then zeros."""
        g = self._group(a.shape)
        o, c = a.shape[:2]
        groups = _ceil(c, g)
        rows = np.zeros((o, groups, LANES), dtype=np.float64)
        for gi in range(groups):
            chunk = a[:, gi * g : (gi + 1) * g].reshape(o, -1)
            rows[:, gi, : chunk.shape[1]] = chunk
        return rows.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """The ``shape`` tensor ``r`` holds (inverse of :meth:`to_rows`)."""
        g = self._group(shape)
        o, c, k, _ = shape
        rr = r.reshape(o, _ceil(c, g), LANES)
        out = np.zeros(shape, dtype=np.float64)
        for gi in range(_ceil(c, g)):
            n = min(g, c - gi * g)
            out[:, gi * g : gi * g + n] = rr[:, gi, : n * k * k].reshape(o, n, k, k)
        return out


class Lane0Rows:
    """``(n,)`` as n rows, value ``i`` in lane 0 of row ``i``."""

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """One row per value.

        Raises:
            ValueError: Not one dimension.
        """
        if len(shape) != 1:
            raise ValueError(f"lane0_rows lays out (n,), not {shape}")
        return shape[0]

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` in lane 0 of each row, the other lanes zero."""
        rows = np.zeros((a.shape[0], LANES), dtype=np.float64)
        rows[:, 0] = a
        return rows

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """Lane 0 of each row."""
        return r[: shape[0], 0].copy()


class RowInterleaved:
    """``(channels, height, width)`` stored ``(height, channels, width)``, row-major."""

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """``ceil(width / 128)`` rows per (row, channel)."""
        c, h, w = shape
        return h * c * _ceil(w, LANES)

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` transposed to ``(height, channels, width)``, each run zero-padded."""
        c, h, w = a.shape
        t = np.zeros((h, c, _ceil(w, LANES) * LANES), dtype=np.float64)
        t[..., :w] = np.transpose(a, (1, 0, 2))
        return t.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """The ``shape`` tensor ``r`` holds (inverse of :meth:`to_rows`)."""
        c, h, w = shape
        return np.transpose(r.reshape(h, c, -1)[..., :w], (1, 0, 2))


class Chunked:
    """The universal kernels' ``(channels, height, width)`` (E07-17): zero-padded
    to the kernel's ``[derived] rows`` x ``cols`` (cols dividing 128) and laid out
    by ``ipu_kernels.pack``'s ``chunk_interleaved``: ``128 // cols`` spatial rows
    share a 128-element chunk, and each chunk holds every channel in turn
    (``pack_input_chunked``). ``guard`` puts ``channels`` zero rows first: the
    headroom the chunk-0 kr = -1 prefetch reads below the data. On unpack the
    padding is cropped (``unpack_output_chunked`` and the crop)."""

    def __init__(self, guard: bool) -> None:
        self.guard = guard

    @staticmethod
    def _padded(shape: tuple[int, ...], plan: CasePlan) -> tuple[int, int, int]:
        if len(shape) != 3:
            raise ValueError(f"chunked lays out (channels, height, width), not {shape}")
        rows, cols = int(plan.derived["rows"]), int(plan.derived["cols"])
        if shape[1] > rows or shape[2] > cols:
            raise ValueError(f"chunked: {shape} does not fit the padded {rows} x {cols}")
        return shape[0], rows, cols

    def _headroom(self, shape: tuple[int, ...]) -> int:
        return shape[0] if self.guard else 0

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """The headroom, then ``ceil(rows / (128 // cols))`` chunks of every channel.

        Raises:
            ValueError: Not three dimensions, or larger than the padded shape.
        """
        return self._headroom(shape) + chunk_interleaved.rows(self._padded(shape, plan), plan)

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` as ``(rows, 128)``: the headroom and the padding zero."""
        c, rows, cols = self._padded(a.shape, plan)
        padded = np.zeros((c, rows, cols), dtype=np.float64)
        padded[:, : a.shape[1], : a.shape[2]] = a
        data = chunk_interleaved.to_rows(padded, plan)
        return np.concatenate([np.zeros((self._headroom(a.shape), LANES)), data])

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """The ``shape`` tensor ``r`` holds; the padding is cropped."""
        padded = self._padded(shape, plan)
        data = chunk_interleaved.from_rows(r[self._headroom(shape) :], plan, padded)
        return data[:, : shape[1], : shape[2]]


class Fpb28Filters:
    """``(filters, 9 * channels + 1)``: row f is filter f's ``(channels, 3, 3)``
    weights, flattened in torch order, then its bias (E07-17). Each filter takes
    ``ceil(channels / 28)`` super-blocks of 256 elements (2 rows: the R0 and R1
    halves); channel ``s`` of a block starts at element ``9 s``. A seeded
    program (``has_bias or apply_relu``, as the template's program decides)
    reads the bias at element 0 of a block, so then the channels start at
    ``1 + 9 s`` and the bias is in every block (one weight index for all
    blocks; the program accumulates it once, from block 0). Element 0 holds
    the bias column only when ``has_bias``; seeded without one (ReLU, no bias)
    it holds 0, so the column is ignored. Unseeded, the column is not stored."""

    @staticmethod
    def _channels(shape: tuple[int, ...]) -> int:
        if len(shape) != 2 or shape[1] < 10 or (shape[1] - 1) % 9:
            raise ValueError(f"fpb28_filters lays out (filters, 9 * channels + 1), not {shape}")
        return (shape[1] - 1) // 9

    @staticmethod
    def _offset(plan: CasePlan) -> int:
        return 1 if plan.params["has_bias"] or plan.params["apply_relu"] else 0

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """Two rows per super-block, ``ceil(channels / 28)`` per filter.

        Raises:
            ValueError: Not ``(filters, 9 * channels + 1)``.
        """
        return shape[0] * _ceil(self._channels(shape), 28) * 2

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` as ``(rows, 128)``: each block's channels, then zeros."""
        f, c = a.shape[0], self._channels(a.shape)
        offset = self._offset(plan)
        blocks = np.zeros((f, _ceil(c, 28), 2 * LANES), dtype=np.float64)
        weights = a[:, :-1].reshape(f, c, 9)
        for sb in range(blocks.shape[1]):
            group = weights[:, sb * 28 : (sb + 1) * 28].reshape(f, -1)
            blocks[:, sb, offset : offset + group.shape[1]] = group
            if offset and plan.params["has_bias"]:
                blocks[:, sb, 0] = a[:, -1]
        return blocks.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """The ``shape`` tensor ``r`` holds; without ``has_bias`` the bias column reads 0."""
        f, c = shape[0], self._channels(shape)
        offset = self._offset(plan)
        blocks = r.reshape(f, _ceil(c, 28), 2 * LANES)
        out = np.zeros(shape, dtype=np.float64)
        for sb in range(blocks.shape[1]):
            n = min(28, c - sb * 28) * 9
            out[:, sb * 28 * 9 : sb * 28 * 9 + n] = blocks[:, sb, offset : offset + n]
        if offset and plan.params["has_bias"]:
            out[:, -1] = blocks[:, 0, 0]
        return out


class Pass0Bias:
    """The pointwise kernels' ``(out,)`` bias (E07-18): ``out * num_passes``
    rows, a grid mirroring the weights (``conv_weight_groups``), the bias at
    lane 0 of each output channel's pass-0 row and every other element zero,
    so the weight row offset indexes both regions. The bias is stored only
    when ``has_bias``: seeded without one (ReLU, no bias) the rows are zero,
    so the tensor is ignored."""

    @staticmethod
    def _check(shape: tuple[int, ...]) -> None:
        if len(shape) != 1:
            raise ValueError(f"pass0_bias lays out (out_channels,), not {shape}")

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """``out * num_passes`` rows.

        Raises:
            ValueError: Not one dimension.
        """
        self._check(shape)
        return shape[0] * int(plan.derived["num_passes"])

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` at lane 0 of rows ``0, P, 2P, ...`` (zero without ``has_bias``)."""
        self._check(a.shape)
        rows = np.zeros((a.shape[0], int(plan.derived["num_passes"]), LANES), dtype=np.float64)
        if plan.params["has_bias"]:
            rows[:, 0, 0] = a
        return rows.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """Lane 0 of each output channel's first row."""
        return r.reshape(shape[0], int(plan.derived["num_passes"]), LANES)[:, 0, 0].copy()


class DepthwiseFilters:
    """The depthwise kernels' ``(channels, 10)`` filters (E07-18): per channel
    the bias, then its 9 taps, in super-blocks of 256 elements (2 rows). A
    seeded program (``has_bias or apply_relu``, as the template's program
    decides) reads 10-element slots, 25 channels a block, the bias first; the
    bias is stored only when ``has_bias`` (seeded without one it is 0, so the
    column is ignored). Unseeded, a slot is the 9 taps, 28 channels a block,
    and the bias column is not stored. The kernel's ``fpb`` (a parameter an
    entry fixes, or a ``[derived]`` value) must agree."""

    @staticmethod
    def _layout(shape: tuple[int, ...], plan: CasePlan) -> tuple[int, int]:
        """(first stored column, channels per block)."""
        if len(shape) != 2 or shape[1] != 10:
            raise ValueError(f"depthwise_filters lays out (channels, 10), not {shape}")
        seeded = bool(plan.params["has_bias"] or plan.params["apply_relu"])
        first, fpb = (0, 25) if seeded else (1, 28)
        given = int(plan.params["fpb"] if "fpb" in plan.params else plan.derived["fpb"])
        if given != fpb:
            raise ValueError(
                f"depthwise_filters: fpb = {given}, but a "
                f"{'seeded' if seeded else 'plain'} program stores {fpb} channels a block"
            )
        return first, fpb

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """Two rows per super-block of ``fpb`` channels.

        Raises:
            ValueError: Not ``(channels, 10)``, or ``fpb`` disagrees with the seed.
        """
        _, fpb = self._layout(shape, plan)
        return _ceil(shape[0], fpb) * 2

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """Each block's channel slots, then zeros."""
        first, fpb = self._layout(a.shape, plan)
        c, slot = a.shape[0], 10 - first
        blocks = _ceil(c, fpb)
        slots = np.zeros((blocks * fpb, slot), dtype=np.float64)
        slots[:c] = a[:, first:]
        if first == 0 and not plan.params["has_bias"]:
            slots[:c, 0] = 0.0
        out = np.zeros((blocks, 2 * LANES), dtype=np.float64)
        out[:, : fpb * slot] = slots.reshape(blocks, fpb * slot)
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """The stored columns back; the bias column reads 0 when it is not stored."""
        first, fpb = self._layout(shape, plan)
        c, slot = shape[0], 10 - first
        blocks = _ceil(c, fpb)
        out = np.zeros(shape, dtype=np.float64)
        out[:, first:] = r.reshape(blocks, 2 * LANES)[:, : fpb * slot].reshape(-1, slot)[:c]
        return out


class ChannelPairs:
    """``depthwise_conv_stride2_16``'s output (E07-19): ``(channels, h, w)`` with
    ``2 * h * w == 128`` and even channels, two channels a row: channel ``2p`` in
    lanes 0..63 of row ``p`` and ``2p + 1`` in lanes 64..127, each ``h x w``
    row-major. That is the tensor flattened, 128 elements a row."""

    @staticmethod
    def _check(shape: tuple[int, ...]) -> None:
        if len(shape) != 3 or shape[0] % 2 or 2 * shape[1] * shape[2] != LANES:
            raise ValueError(
                f"channel_pairs lays out (even channels, h, w) with 2 * h * w = {LANES}, not {shape}"
            )

    def rows(self, shape: tuple[int, ...], plan: CasePlan) -> int:
        """``channels / 2`` rows.

        Raises:
            ValueError: Not ``(even channels, h, w)`` with ``2 * h * w == 128``.
        """
        self._check(shape)
        return shape[0] // 2

    def to_rows(self, a: Array, plan: CasePlan) -> Array:
        """``a`` flattened, 128 elements a row."""
        self._check(a.shape)
        return np.asarray(a, dtype=np.float64).reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan, shape: tuple[int, ...]) -> Array:
        """The ``shape`` tensor ``r`` holds."""
        self._check(shape)
        return r.reshape(shape)


tiled_guard = HaloTiled(halo=0, guard=True)
halo_tiled_guard = HaloTiled(halo=1, guard=True)
halo_tiled = HaloTiled(halo=1, guard=False)
halo_tiled_output = HaloTiledOutput(halo=1)
conv_weight_groups = ConvWeightGroups()
lane0_rows = Lane0Rows()
row_interleaved = RowInterleaved()
chunked_guard = Chunked(guard=True)
chunked = Chunked(guard=False)
fpb28_filters = Fpb28Filters()
pass0_bias = Pass0Bias()
depthwise_filters = DepthwiseFilters()
channel_pairs = ChannelPairs()


#: The value ``pixels64_pad_junk`` writes into an odd width's pad pixel.
PAD_JUNK = 3.0
HALF = LANES // 2


class Pixels64:
    """``[h, w, c]``: two pixels a row (P64) when ``c <= 64``, else one.

    Args:
        pad: The value of an odd width's pad pixel.
        flag: A plan parameter that must also be set for P64 (None: always).
    """

    def __init__(self, pad: float = 0.0, flag: str | None = None) -> None:
        self.pad = pad
        self.flag = flag

    def _p64(self, c: int, plan: CasePlan | None) -> bool:
        if c > HALF:
            return False
        return self.flag is None or bool(plan is not None and plan.params[self.flag])

    def rows(self, shape: tuple[int, ...], plan: CasePlan | None = None) -> int:
        """``h * ceil(w / 2)`` rows in P64, else ``h * w``."""
        h, w, c = (int(n) for n in shape)
        return h * ((w + 1) // 2) if self._p64(c, plan) else h * w

    def to_rows(self, a: Array, plan: CasePlan | None = None) -> Array:
        """``a`` as rows, zero past ``c`` (the pad pixel ``pad``)."""
        a = np.asarray(a, dtype=np.float64)
        h, w, c = a.shape
        if not self._p64(c, plan):
            out = np.zeros((h * w, LANES))
            out[:, :c] = a.reshape(h * w, c)
            return out
        out = np.zeros((h, 2 * ((w + 1) // 2), HALF))
        out[:, :w, :c] = a
        if w % 2 and self.pad:
            out[:, w, :] = self.pad
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: CasePlan | None, shape: tuple[int, ...]) -> Array:
        """The ``shape`` image ``r`` holds."""
        h, w, c = (int(n) for n in shape)
        r = np.asarray(r)
        if not self._p64(c, plan):
            return r[: h * w, :c].reshape(h, w, c)
        return r.reshape(h, -1, HALF)[:, :w, :c]


pixels64 = Pixels64()
pixels64_pad_junk = Pixels64(pad=PAD_JUNK)
pixels_y_p64 = Pixels64(flag="y_p64")
