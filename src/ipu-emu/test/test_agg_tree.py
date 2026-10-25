"""AGG.SUM and AGG.SUM.FIRST: the pairwise FP32 tree (ADR 0008, E-2).

``ARCH-stage-acc.md``, "Prototype amendment: FP32 arithmetic and the AGG
trees": 128 leaves (lanes from ``valid_elements`` on are +0.0), seven levels
adding lanes ``(2j, 2j+1)`` with the lower half first, round to nearest even
per add, subnormals kept, the N-1 NaN rule, a -0.0 root written +0.0, and
``ACC_OVERFLOW`` when any add of two finite operands gives an infinity.

Every expected value is a hand-written bit pattern or an exact sum.
"""

from __future__ import annotations

import struct

import pytest
from emu_support import ElementFormat, make_state

from ipu_emu.emulator import run_until_complete
from ipu_isa.cr_halves import ds
from ipu_isa.faults import ArithmeticEvent
from ipu_isa.geometry import LANES

OVERFLOW = ArithmeticEvent.ACC_OVERFLOW
NAN = ArithmeticEvent.NAN_RESULT
DEST = 7

ONE = 0x3F800000
HALF_ULP_OF_ONE = 0x33800000  # 2^-24
NEG_ZERO = 0x80000000
POS_INF = 0x7F800000
NEG_INF = 0xFF800000
DEFAULT_NAN = 0xFFC00000
BIG = 0x7F7FFFFF  # the largest finite FP32 (about 3.4e38)
NEG_BIG = 0xFF7FFFFF
SMALLEST_SUBNORMAL = 0x00000001  # 2^-149
SMALLEST_NORMAL = 0x00800000  # 2^-126
NEG_HALF_SMALLEST_NORMAL = 0x80400000  # -2^-127, a subnormal


def _run(
    mnemonic: str,
    lanes: dict[int, int],
    *,
    valid: int = LANES,
    fill: int = 0,
    seed: int = 0,
    fmt: ElementFormat = ElementFormat.FP32,
):
    """Run one AGG word on MULT_RES lanes (bit patterns; others *fill*); return
    (R_ACC[DEST] bits, the arithmetic flags)."""
    state = make_state(f"{mnemonic} LR0 CR15.H ;;\nHALT ;;", fmt=fmt)
    state.set_cr_half(15, True, ds(valid))
    state.regfile.set_lr(0, DEST)
    words = [lanes.get(i, fill) for i in range(LANES)]
    state.regfile.mutable("mult_res")[:] = struct.pack(f"<{LANES}I", *words)
    state.regfile.set_r_acc_word(DEST, seed)
    run_until_complete(state)
    return state.regfile.get_r_acc_word(DEST), state.arith_flags


@pytest.mark.parametrize("fmt", [ElementFormat.FP32, ElementFormat.NX8], ids=lambda f: f.value)
def test_level_one_pairs_round_before_the_sum(fmt):
    """(1 + 2^-24) is a tie that rounds to 1 at level 1, and (2^-24 + 0) is
    2^-24; 1 + 2^-24 rounds to 1 again. A left fold in float64 gives 1 + 2^-23."""
    got, flags = _run("AGG.SUM.FIRST", {0: ONE, 1: HALF_ULP_OF_ONE, 2: HALF_ULP_OF_ONE}, fmt=fmt)
    assert got == ONE and flags == set()


def test_pairs_small_lanes_together():
    """Lanes 0 and 1 meet first: 2^-24 + 2^-24 = 2^-23 is exact and survives 1."""
    got, _ = _run("AGG.SUM.FIRST", {0: HALF_ULP_OF_ONE, 1: HALF_ULP_OF_ONE, 2: ONE})
    assert got == 0x3F800001  # 1 + 2^-23


def test_halves_meet_only_at_the_root():
    """1 in lane 0 and -1 in lane 64 cancel at level 7 only; 2^-30 in lane 1 is
    lost against 1 at level 1, so the root is 0, not 2^-30."""
    got, _ = _run("AGG.SUM.FIRST", {0: ONE, 1: 0x30800000, 64: 0xBF800000})
    assert got == 0


def test_lanes_from_valid_elements_on_are_plus_zero():
    """Lanes 3 and up hold NaN, which the tree never sees: 1 + 2 + 3 = 6."""
    lanes = {0: ONE, 1: 0x40000000, 2: 0x40400000}
    got, flags = _run("AGG.SUM.FIRST", lanes, valid=3, fill=0x7FC00001)
    assert got == 0x40C00000 and flags == set()


def test_no_valid_lanes_sum_to_plus_zero():
    got, flags = _run("AGG.SUM.FIRST", {}, valid=0, fill=0x7FC00001)
    assert got == 0 and flags == set()


def test_all_negative_zero_writes_plus_zero():
    got, _ = _run("AGG.SUM.FIRST", {}, fill=NEG_ZERO)
    assert got == 0


def test_running_sum_of_negative_zeros_is_plus_zero():
    """The -0.0 root is +0.0 before the final add: add(+0.0, -0.0) = +0.0."""
    got, _ = _run("AGG.SUM", {}, fill=NEG_ZERO, seed=NEG_ZERO)
    assert got == 0


def test_subnormals_are_kept():
    """128 * 2^-149 = 2^-142, exact: nothing flushes to zero."""
    got, _ = _run("AGG.SUM.FIRST", {}, fill=SMALLEST_SUBNORMAL)
    assert got == 0x00000080


def test_a_subnormal_result_is_kept():
    """2^-126 + (-2^-127) = 2^-127, a subnormal."""
    got, _ = _run("AGG.SUM.FIRST", {0: SMALLEST_NORMAL, 1: NEG_HALF_SMALLEST_NORMAL})
    assert got == 0x00400000


def test_inf_plus_minus_inf_is_the_default_nan():
    got, flags = _run("AGG.SUM.FIRST", {0: POS_INF, 64: NEG_INF})
    assert got == DEFAULT_NAN and flags == {NAN}


def test_an_invalid_add_in_the_lower_half_wins_over_a_nan_in_the_upper():
    """(inf + -inf) in lanes 0-1 is 0xFFC00000; it is the first operand at
    every later level, so lane 64's NaN payload is lost."""
    got, _ = _run("AGG.SUM.FIRST", {0: POS_INF, 1: NEG_INF, 64: 0x7FC00055})
    assert got == DEFAULT_NAN


def test_the_lowest_nan_lane_wins_and_is_quietened():
    """Signalling NaNs in lanes 5 and 70: lane 5's payload, quiet bit set."""
    got, flags = _run("AGG.SUM.FIRST", {5: 0x7F800005, 70: 0x7F800046})
    assert got == 0x7FC00005 and flags == {NAN}


def test_a_nan_second_operand_beats_an_infinity():
    got, _ = _run("AGG.SUM.FIRST", {0: POS_INF, 1: 0xFF800009})
    assert got == 0xFFC00009


def test_an_overflowing_tree_add_sets_acc_overflow():
    """Lanes 0, 1 overflow to +inf, lanes 2, 3 to -inf, and inf + -inf is NaN:
    the stored NaN and the overflow are both flagged."""
    lanes = {0: BIG, 1: BIG, 2: NEG_BIG, 3: NEG_BIG}
    got, flags = _run("AGG.SUM.FIRST", lanes)
    assert got == DEFAULT_NAN and flags == {OVERFLOW, NAN}


def test_an_infinite_lane_is_no_overflow():
    got, flags = _run("AGG.SUM.FIRST", {0: POS_INF}, fill=ONE)
    assert got == POS_INF and flags == set()


def test_the_final_add_can_overflow():
    got, flags = _run("AGG.SUM", {0: BIG}, seed=BIG)
    assert got == POS_INF and flags == {OVERFLOW}


def test_first_ignores_r_acc_and_the_running_form_adds_it_second():
    lanes = {0: ONE}
    first, _ = _run("AGG.SUM.FIRST", lanes, seed=0x40000000)
    running, _ = _run("AGG.SUM", lanes, seed=0x40000000)
    assert (first, running) == (ONE, 0x40400000)  # 1, and 1 + 2 = 3


def test_the_tree_nan_is_the_first_operand_of_the_final_add():
    got, _ = _run("AGG.SUM", {0: 0x7FC00001}, seed=0x7FC00002)
    assert got == 0x7FC00001


def test_a_nan_in_r_acc_is_kept_quiet():
    got, flags = _run("AGG.SUM", {0: ONE}, seed=0x7F800003)
    assert got == 0x7FC00003 and flags == {NAN}
