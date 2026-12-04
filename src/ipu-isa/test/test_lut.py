"""The AaQ LUT layout, its entry format and its table images (ADR 0007, ADR 0008)."""

import math

import pytest

from ipu_isa.errors import IsaValueError
from ipu_isa.lut import (
    DEFAULT_TABLES,
    SEGMENT_BYTES,
    TABLE_BITS,
    OutOfRange,
    decode_entry,
    decode_metadata,
    default_image,
    encode_entry,
    entry_points,
    image_rows,
    load_segment,
    lut_image,
    segment_payload,
    table_entries,
)


def _load(rows):
    table, meta = 0, None
    for addr, row in enumerate(rows):
        table, new_meta = load_segment(table, addr, segment_payload(row))
        meta = new_meta if new_meta is not None else meta
    return table, meta


def test_five_rows_fill_the_table_and_metadata():
    rows = lut_image(
        lambda x: 1 / (1 + math.exp(-x)),
        range_mode=2,
        range_exp=3,
        out_of_range=OutOfRange(pos_c=1.0),
    )
    assert len(rows) == 5
    assert all(len(r) == SEGMENT_BYTES for r in rows)
    table, meta = _load(rows)
    assert table < 1 << TABLE_BITS
    fields = decode_metadata(meta)
    assert fields.max_exp_num == 3 + 127
    assert fields.range_mode == 2
    assert decode_entry(fields.pos_c) == 1.0
    points = entry_points(2, 3)
    for code, x in zip(table_entries(table), points, strict=True):
        assert decode_entry(code) == pytest.approx(1 / (1 + math.exp(-x)), rel=2**-8)


def test_version3_entry_points_match_the_spec_example():
    points = entry_points(2, 1)  # range -2..2, interval 4/256
    assert points[0] == -2 + 4 / 256
    assert points[127] == 0.0 and math.copysign(1, points[127]) == -1
    assert points[128] == 0.0 and math.copysign(1, points[128]) == 1
    assert points[-1] == 2 - 4 / 256


def test_entry_round_trip():
    assert decode_entry(encode_entry(1.5)) == 1.5
    assert decode_entry(encode_entry(-0.25)) == -0.25


def test_segment_needs_128_bytes_and_a_valid_address():
    with pytest.raises(IsaValueError):
        segment_payload(bytes(64))
    with pytest.raises(IsaValueError):
        load_segment(0, 5, 0)
    with pytest.raises(IsaValueError):
        entry_points(3, 0)


def test_entry_is_the_top_17_bits_rounded_half_up():
    assert encode_entry(2 / 3) == 0x7E55  # 0x3F2AAAAB: the dropped 15 bits are below half
    assert encode_entry(1 / 2**0.5) == 0x7E6A  # 0x3F3504F3
    assert encode_entry(1.0 + 2**-9) == 0x7F01  # 0x3F804000: exactly half, rounded up
    assert decode_entry(0x7E55) == 0.666015625  # 0x3F2A8000


def test_image_rows_places_entries_and_metadata():
    rows = image_rows(list(range(256)), max_exp_num=130, range_mode=2, neg_mode=1)
    table, meta = _load(rows)
    assert table_entries(table) == list(range(256))
    fields = decode_metadata(meta)
    assert (fields.max_exp_num, fields.range_mode, fields.neg_mode, fields.pos_mode) == (
        130,
        2,
        1,
        0,
    )


def test_image_rows_refuses_a_wrong_count_or_field():
    with pytest.raises(IsaValueError, match="256 entries"):
        image_rows([0] * 255)
    with pytest.raises(IsaValueError, match="no LUT metadata field"):
        image_rows([0] * 256, scale=1)


@pytest.mark.parametrize(
    ("name", "entry0", "entry128"),
    [
        ("exp2", 0x7F00, 0x7F6A),  # 1, 2^0.5 (exponent 127, mantissa 106/256)
        ("reciprocal", 0x7F00, 0x7E55),  # 1, 1/1.5
        ("rsqrt", 0x7F00, 0x7E6A),  # 1, 1/sqrt(2)
    ],
)
def test_the_fixed_default_tables(name, entry0, entry128):
    table, meta = _load(default_image(name))
    codes = table_entries(table)
    assert (codes[0], codes[128]) == (entry0, entry128)
    assert meta == 0


def test_the_gelu_default_table():
    table, meta = _load(default_image("gelu"))
    fields = decode_metadata(meta)
    assert (fields.max_exp_num, fields.range_mode) == (130, 2)  # version 3, R = 8
    assert (fields.pos_mode, fields.neg_mode, fields.neg_c) == (0, 1, 0)
    codes = table_entries(table)
    assert codes[128] == 0 and codes[127] == 0x10000  # gelu(+0), gelu(-0)
    assert codes[144] == 0x7EAF  # gelu(1) = 0.8413 (0x3F57625F)


def test_default_tables_are_listed_and_unknown_names_refused():
    assert DEFAULT_TABLES == ("exp2", "reciprocal", "rsqrt", "gelu")
    with pytest.raises(IsaValueError, match="no default LUT table"):
        default_image("tanh")
