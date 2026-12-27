"""Chaining kernels in memory (E06-15): one step's output region is the next
step's input, on one model, with no file between them."""

from __future__ import annotations

import builtins
import io
import os
from pathlib import Path

import numpy as np
import pytest

from ipu_emu.errors import ConfigurationError
from ipu_harness.chain import Chain, Resident
from ipu_harness.manifest import load_manifest
from ipu_harness.params import PlanError
from ipu_harness.runner import RunOptions
from ipu_harness.variants import variant
from ipu_isa.formats import ElementFormat, addressable_rows

E4 = variant("e4")

#: y = x * s, quantized back to the case's NX8 type (so y can be the next x).
#: ACTIVATE.QUANTIZE stores exactly one row (ADR 0007).
ASM = """\
    SET LR0 CR0 ;
    SET LR1 CR0 ;;
row_loop:
    LD.MULT R0 LR1 {{ cr.x }} ;;
    MULT.VE LR0 {{ cr.s }} 0 LR0 CR15.L {{ cr.qf }}.L ;
    ACC.ADD.FIRST ;;
    ACTIVATE.QUANTIZE identity CR15.L {{ cr.qf }}.L {{ cr.y }} LR1 ;;
    ADD LR1 LR1 CR1 ;;
    BLT.S LR1 {{ cr.rows }} row_loop ;;
    HALT ;;
"""

TOML = """\
[kernel]
op = "scale8"
formats = ["e4"]

[params]
rows = {{ type = "int", min = 1, max = 8 }}
s    = {{ type = "float" }}

[inputs.x]
shape = ["rows", 128]
{x_row}

[outputs.y]
shape = ["rows", 128]
{y_row}
[derived]
qf = "case_qf"

[abi]
x    = "CR2"
y    = "CR3"
rows = "CR4"
s    = "CR5"
qf   = "CR7"

[golden]
reference = "reference.py:reference"
tolerance = {{ e4 = "EXACT" }}

[cases.default]
rows = 2
s = 2.0
"""

REFERENCE = '''\
import numpy as np


def reference(x, *, rows, s):
    """y = x * s (the harness quantizes it as y is stored)."""
    return {"y": np.asarray(x, dtype=np.float64) * s}
'''


def _kernel(root: Path, name: str = "scale8", *, y_row: str = "", x_row: str = "") -> Path:
    directory = root / "elementwise" / name
    directory.mkdir(parents=True)
    (directory / f"{name}.asm").write_text(ASM)
    (directory / "reference.py").write_text(REFERENCE)
    (directory / "kernel.toml").write_text(
        TOML.replace('op = "scale8"', f'op = "{name}"').format(y_row=y_row, x_row=x_row)
    )
    return directory


@pytest.fixture
def first(tmp_path):
    """Leaves y at rows 64.."""
    return load_manifest(_kernel(tmp_path, "first", y_row="row = 64"))


@pytest.fixture
def second(tmp_path):
    """Reads x wherever the chain says, leaves y at rows 128.."""
    return load_manifest(_kernel(tmp_path, "second", y_row="row = 128"))


#: Small integers, and scales that are powers of two: every product is exact in E4.
X = (np.arange(2 * 128).reshape(2, 128) % 17 - 8).astype(np.float64)
SCALE_2 = {"rows": 2, "s": 2.0}
SCALE_TIMES_4 = {"rows": 2, "s": 4.0}


def test_a_scale_chained_into_a_scale(first, second):
    chain = Chain(E4)
    one = chain.run(first, SCALE_2, {"x": X})
    assert one.result.halted and not one.result.comparisons  # not checked
    assert one.resident["y"] == Resident(64, 2, None, E4)
    assert chain.model.read_register("lr", 1) == 2  # the program's own result (rows)
    two = chain.run(second, SCALE_TIMES_4, {"x": one.resident["y"]}, check=True)
    assert two.result.placement is not None and two.result.placement.region("x").base_row == 64
    assert two.result.passed, two.result.describe()
    assert two.result.comparisons  # held to the reference of the resident input
    np.testing.assert_array_equal(two.result.outputs["y"], X * 2 * 4)


def test_only_two_resident_inputs_of_a_step_may_share_rows(tmp_path):
    """The host writes each array input: a second one on the rows of the first
    would replace it, and the step compute with the wrong x."""
    directory = _kernel(tmp_path, "pair")
    toml = directory / "kernel.toml"
    second_input = '[inputs.r]\nshape = ["rows", 128]\n\n[outputs.y]'
    text = toml.read_text().replace("[outputs.y]", second_input)
    toml.write_text(text.replace('s    = "CR5"', 's    = "CR5"\nr    = "CR6"'))
    reference = directory / "reference.py"
    reference.write_text(reference.read_text().replace("(x, *", "(x, r, *"))
    pair, chain = load_manifest(directory), Chain(E4)
    for r in (4, 5):
        with pytest.raises(PlanError, match="r .* overlaps x"):
            chain.run(pair, SCALE_2, {"x": X, "r": 5 - X}, at={"x": 4, "r": r})
    y = chain.run(pair, SCALE_2, {"x": X, "r": 5 - X}).resident["y"]
    with pytest.raises(PlanError, match="overlaps"):
        chain.run(pair, SCALE_2, {"x": y, "r": X}, at={"r": y.base_row})
    assert chain.run(pair, SCALE_2, {"x": y, "r": y}, check=True).result.passed


def test_a_mismatched_layout_fails_before_running(first, second):
    chain = Chain(E4)
    resident = chain.run(first, SCALE_2, {"x": X}).resident["y"]
    stats = chain.model.stats()
    for wrong in (
        Resident(resident.base_row, resident.rows, "no_such_pack", resident.format),
        Resident(resident.base_row, resident.rows, resident.pack, variant("e5")),
        Resident(resident.base_row, resident.rows + 1, resident.pack, resident.format),
    ):
        with pytest.raises(ConfigurationError, match="laid out"):
            chain.run(second, SCALE_TIMES_4, {"x": wrong})
    assert chain.model.stats() == stats  # nothing ran


def test_a_resident_cannot_move_an_input_pinned_in_kernel_toml(tmp_path, first):
    pinned = load_manifest(_kernel(tmp_path, "pinned", x_row="row = 10", y_row="row = 128"))
    chain = Chain(E4)
    resident = chain.run(first, SCALE_2, {"x": X}).resident["y"]
    with pytest.raises(ConfigurationError, match="pinned to row 10"):
        chain.run(pinned, SCALE_TIMES_4, {"x": resident})


def test_a_resident_overlapping_another_region_is_a_placement_error(tmp_path, first):
    clash = load_manifest(_kernel(tmp_path, "clash", y_row="row = 65"))
    chain = Chain(E4)
    resident = chain.run(first, SCALE_2, {"x": X}).resident["y"]  # rows 64..65
    with pytest.raises(PlanError, match="overlaps"):
        chain.run(clash, SCALE_TIMES_4, {"x": resident})


def test_a_resident_a_later_step_wrote_over_is_stale(tmp_path, first, second):
    again = load_manifest(_kernel(tmp_path, "again", y_row="row = 64"))
    chain = Chain(E4)
    one = chain.run(first, SCALE_2, {"x": X}).resident["y"]  # rows 64..65
    two = chain.run(second, SCALE_TIMES_4, {"x": one}).resident["y"]  # one stays live
    chain.run(again, SCALE_2, {"x": X})  # its y takes rows 64..65 again
    with pytest.raises(ConfigurationError, match="no longer in XMEM"):
        chain.run(second, SCALE_TIMES_4, {"x": one})
    assert chain.run(first, SCALE_TIMES_4, {"x": two}).result.halted  # two is still live


def test_a_step_refused_before_it_writes_keeps_the_residents(tmp_path, first, second):
    clash = load_manifest(_kernel(tmp_path, "clash", y_row="row = 65"))
    chain = Chain(E4)
    resident = chain.run(first, SCALE_2, {"x": X}).resident["y"]
    with pytest.raises(PlanError, match="overlaps"):
        chain.run(clash, SCALE_TIMES_4, {"x": resident})
    with pytest.raises(ConfigurationError, match="takes inputs"):
        chain.run(second, SCALE_TIMES_4, {"xx": resident})
    assert chain.run(second, SCALE_TIMES_4, {"x": resident}).result.halted


def test_a_resident_from_elsewhere_is_refused(first, second):
    with pytest.raises(ConfigurationError, match="not this chain's"):
        Chain(E4).run(first, SCALE_2, {"x": Resident(64, 2, None, E4)})
    theirs = Chain(E4).run(first, SCALE_2, {"x": X}).resident["y"]
    mine = Chain(E4)
    mine.run(first, SCALE_2, {"x": X})  # an equal resident, but this chain's own
    with pytest.raises(ConfigurationError, match="not this chain's"):
        mine.run(second, SCALE_TIMES_4, {"x": theirs})
    with pytest.raises(ConfigurationError, match="rows >= 1"):
        Resident(0, 0, None, E4)


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*")}


def test_no_tensor_file_is_written_or_read_between_steps(first, second, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    chain = Chain(E4)
    one = chain.run(first, SCALE_2, {"x": X})
    before = _tree(tmp_path)
    opened = []

    def watching(real):
        def open_(file, mode="r", *args, **kwargs):
            opened.append((str(file), mode))
            return real(file, mode, *args, **kwargs)

        return open_

    monkeypatch.setattr(builtins, "open", watching(builtins.open))
    monkeypatch.setattr(io, "open", watching(io.open))
    monkeypatch.setattr(np, "save", lambda *a, **k: pytest.fail("np.save between steps"))
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("np.load between steps"))
    chain.run(second, SCALE_TIMES_4, {"x": one.resident["y"]})
    assert not [f for f, mode in opened if set(mode) & set("wax+") or f.endswith(".npy")]
    assert _tree(tmp_path) == before
    assert os.getcwd() == str(tmp_path)


@pytest.mark.parametrize(
    ("inputs", "match"),
    [
        ({}, "takes inputs"),
        ({"x": X, "z": X}, "takes inputs"),
        ({"x": np.full((2, 128), np.nan)}, "not finite"),
        ({"x": X[:1]}, "shape"),
    ],
)
def test_the_inputs_must_be_the_kernels(first, inputs, match):
    with pytest.raises(ConfigurationError, match=match):
        Chain(E4).run(first, SCALE_2, inputs)


def test_each_step_writes_its_own_trace(first, second, tmp_path):
    trace = tmp_path / "run.jsonl"
    chain = Chain(E4, options=RunOptions(trace=trace))
    one = chain.run(first, SCALE_2, {"x": X})
    chain.run(second, SCALE_TIMES_4, {"x": one.resident["y"]})
    assert (tmp_path / "run.0.jsonl").is_file() and (tmp_path / "run.1.jsonl").is_file()


def test_a_chain_takes_no_input_files(tmp_path):
    with pytest.raises(ConfigurationError, match="--input"):
        Chain(E4, options=RunOptions(inputs={"x": tmp_path / "x.npy"}))


# --- at: a step's own regions where the caller puts them ----------------------------


@pytest.fixture
def free(tmp_path):
    """Places x and y by first fit."""
    return load_manifest(_kernel(tmp_path, "free"))


def test_at_places_an_output_and_an_array_input(free):
    chain = Chain(E4)
    step = chain.run(free, SCALE_2, {"x": X}, at={"y": 200, "x": 40})
    placement = step.result.placement
    assert placement is not None
    assert (placement.region("x").base_row, placement.region("y").base_row) == (40, 200)
    assert step.resident["y"] == Resident(200, 2, None, E4)
    np.testing.assert_array_equal(
        chain.run(free, SCALE_TIMES_4, {"x": step.resident["y"]}, check=True).result.outputs["y"],
        X * 8,
    )


def test_a_region_placed_with_at_makes_what_it_covers_stale(first, free, second):
    chain = Chain(E4)
    one = chain.run(first, SCALE_2, {"x": X}).resident["y"]  # rows 64..65
    chain.run(free, SCALE_2, {"x": X}, at={"y": 65})
    with pytest.raises(ConfigurationError, match="no longer in XMEM"):
        chain.run(second, SCALE_TIMES_4, {"x": one})


@pytest.mark.parametrize(
    ("at", "match"),
    [
        ({"z": 0}, "at names 'z', which is no tensor"),
        ({"x": 0}, "at names input x, which is resident"),
        ({"y": 100}, "pinned to row 128 in kernel.toml; at gives 100"),
        ({"y": -1}, "not a row"),
    ],
)
def test_at_must_name_a_region_the_step_places(first, second, at, match):
    chain = Chain(E4)
    resident = chain.run(first, SCALE_2, {"x": X}).resident["y"]
    with pytest.raises(ConfigurationError, match=match):
        chain.run(second, SCALE_TIMES_4, {"x": resident}, at=at)
    assert chain.run(second, SCALE_TIMES_4, {"x": resident}, at={"y": 128}).result.halted


def test_an_aaq_store_leaves_the_rows_after_an_output_live(first, free, second):
    """ADR 0007: each store writes its row only (ST.AAQ's spill left with it)."""
    chain = Chain(E4)
    one = chain.run(first, SCALE_2, {"x": X}).resident["y"]  # rows 64..65
    chain.run(free, SCALE_2, {"x": X}, at={"y": 62})  # y at rows 62..63
    assert chain.run(second, SCALE_TIMES_4, {"x": one}).result.halted


def test_a_resident_meets_an_expression_pin(tmp_path, first):
    pinned = load_manifest(_kernel(tmp_path, "expr", x_row='row = "rows * 32"', y_row="row = 128"))
    chain = Chain(E4)
    resident = chain.run(first, SCALE_2, {"x": X}).resident["y"]  # row 64 == 2 * 32
    assert chain.run(pinned, SCALE_TIMES_4, {"x": resident}).result.halted


def _maybe(tmp_path: Path) -> Path:
    """free, with an output z only when ``extra``."""
    directory = _kernel(tmp_path, "maybe")
    toml = (directory / "kernel.toml").read_text()
    toml = toml.replace("s    = {", 'extra = { type = "bool", default = false }\ns    = {')
    toml = toml.replace("[abi]", '[outputs.z]\nshape = ["rows", 128]\nwhen = "extra"\n\n[abi]')
    toml = toml.replace('s    = "CR5"', 's    = "CR5"\nz    = "CR6"')
    (directory / "kernel.toml").write_text(toml)
    return directory


def test_an_output_its_case_lacks_is_no_resident(tmp_path):
    step = Chain(E4).run(load_manifest(_maybe(tmp_path)), SCALE_2, {"x": X})
    assert set(step.resident) == {"y"}


def test_at_cannot_name_an_output_its_case_lacks(tmp_path):
    with pytest.raises(ConfigurationError, match="'z', which is no tensor of this case"):
        Chain(E4).run(load_manifest(_maybe(tmp_path)), SCALE_2, {"x": X}, at={"z": 0})


# --- hold: a resident later steps place around ------------------------------------


def test_a_held_resident_is_placed_around(free, second):
    chain = Chain(E4)
    held = chain.hold(chain.run(free, SCALE_2, {"x": X}, at={"y": 0, "x": 10}).resident["y"])
    step = chain.run(free, SCALE_TIMES_4, {"x": X})  # first fit would put x on rows 0..1
    assert step.result.placement is not None
    assert step.result.placement.region("x").base_row >= 2
    two = chain.run(second, SCALE_TIMES_4, {"x": held}, check=True)  # still live; read in place
    np.testing.assert_array_equal(two.result.outputs["y"], X * 8)


@pytest.mark.parametrize("at", [{"y": 64}, {"y": 65}])  # on it; over its last row
def test_a_step_that_would_write_a_held_resident_fails_before_it_runs(first, free, at):
    chain = Chain(E4)
    held = chain.hold(chain.run(first, SCALE_2, {"x": X}).resident["y"])  # rows 64..65
    stats = chain.model.stats()
    with pytest.raises(PlanError, match=r"held tensor \(rows 64..65\)"):
        chain.run(free, SCALE_2, {"x": X}, at=at)
    assert chain.model.stats() == stats
    chain.release(held)
    chain.run(free, SCALE_2, {"x": X}, at={"y": 64})
    with pytest.raises(ConfigurationError, match="cannot hold"):
        chain.hold(held)  # released, then written over


def test_only_a_live_resident_of_the_chain_can_be_held_or_released(first):
    chain = Chain(E4)
    resident = chain.run(first, SCALE_2, {"x": X}).resident["y"]
    with pytest.raises(ConfigurationError, match="cannot hold"):
        chain.hold(Resident(64, 2, None, E4))
    with pytest.raises(ConfigurationError, match="does not hold"):
        chain.release(resident)
    assert chain.hold(chain.hold(resident)) is resident
    chain.release(resident)


def test_a_kept_table_id_is_the_held_tensors_in_every_step(free, second):
    chain = Chain(E4)
    held = chain.hold(chain.run(free, SCALE_2, {"x": X}).resident["y"])
    for table_id in (15, 14):  # the last one given is the one it has
        assert chain.keep_id(held, table_id) is held
        other = chain.run(free, SCALE_2, {"x": X}).resident["y"]
        assert other.table_id != table_id  # no table of a step that does not use it
        into = chain.run(free, SCALE_2, {"x": X}, at={"y": held}).resident["y"]
        assert into.table_id == table_id
    chain.run(second, SCALE_TIMES_4, {"x": held}, check=True)


def test_a_kept_table_id_is_one_tables_of_a_step_that_reads_the_tensor_twice(tmp_path, free):
    directory = _kernel(tmp_path, "twice")
    toml = directory / "kernel.toml"
    text = toml.read_text().replace(
        "[outputs.y]", '[inputs.r]\nshape = ["rows", 128]\n\n[outputs.y]'
    )
    toml.write_text(text.replace('s    = "CR5"', 's    = "CR5"\nr    = "CR6"'))
    reference = directory / "reference.py"
    reference.write_text(reference.read_text().replace("(x, *", "(x, r, *"))
    twice, chain = load_manifest(directory), Chain(E4)
    held = chain.hold(chain.run(free, SCALE_2, {"x": X}).resident["y"])
    chain.keep_id(held, 15)
    step = chain.run(twice, SCALE_2, {"x": held, "r": held}, check=True)
    assert step.result.passed, step.result.describe()
    ids = step.result.table_ids
    assert ids["x"] == 15 and ids["r"] != 15
    assert [(t.tensor, t.was, t.now) for t in step.retags] == [("r", 15, ids["r"])]


def test_a_kept_table_id_is_a_free_one_of_a_held_tensor(free):
    chain = Chain(E4)
    a = chain.run(free, SCALE_2, {"x": X}).resident["y"]
    with pytest.raises(ConfigurationError, match="does not hold"):
        chain.keep_id(a, 15)
    chain.keep_id(chain.hold(a), 15)
    b = chain.hold(chain.run(free, SCALE_2, {"x": X}).resident["y"])
    for table_id, match in ((15, "is rows"), (16, "one of 0"), (-1, "one of 0")):
        with pytest.raises(ConfigurationError, match=match):
            chain.keep_id(b, table_id)
    chain.release(a)  # and gives its ID up
    chain.keep_id(b, 15)


# --- kernel start: R_MASK is all ones unless the kernel keeps it -----------------------

ALL_LANES = bytes([255]) * 128


def test_every_step_starts_with_r_mask_all_ones(free):
    chain = Chain(E4)
    chain.run(free, SCALE_2, {"x": X})
    chain.model.write_register("r_mask", bytes(128))  # as a step that masks lanes leaves it
    chain.run(free, SCALE_2, {"x": X})
    assert chain.model.read_register("r_mask") == ALL_LANES


def test_a_kernel_that_keeps_its_mask_finds_the_one_the_step_before_left(tmp_path):
    keeper = load_manifest(_kernel(tmp_path, "keeper"))
    toml = keeper.directory / "kernel.toml"
    toml.write_text(
        toml.read_text().replace('formats = ["e4"]', 'formats = ["e4"]\nkeeps_mask = true')
    )
    keeper = load_manifest(keeper.directory)
    assert keeper.keeps_mask
    chain = Chain(E4)
    chain.run(keeper, SCALE_2, {"x": X})
    chain.model.write_register("r_mask", bytes(128))
    chain.run(keeper, SCALE_2, {"x": X})
    assert chain.model.read_register("r_mask") == bytes(128)


# --- slices and reserve: parts of one tensor ------------------------------------------

X4 = np.concatenate([X, X[::-1]])  # 4 rows
FOUR_ROWS = {"rows": 4, "s": 1.0}


def test_a_slice_of_a_resident_is_an_input(first, second):
    chain = Chain(E4)
    whole = chain.run(first, {"rows": 4, "s": 2.0}, {"x": X4}).resident["y"]  # rows 64..67
    part = whole.slice(2, 2)
    assert (part.base_row, part.rows, part.root()) == (66, 2, whole)
    two = chain.run(second, SCALE_TIMES_4, {"x": part}, check=True)
    assert two.result.passed, two.result.describe()
    np.testing.assert_array_equal(two.result.outputs["y"], X4[2:] * 8)


@pytest.mark.parametrize(("first_row", "rows"), [(-1, 1), (0, 0), (3, 2)])
def test_a_slice_is_rows_of_the_tensor(first_row, rows):
    with pytest.raises(ConfigurationError, match="a slice of rows"):
        Resident(64, 4, None, E4).slice(first_row, rows)


def test_steps_write_into_slices_of_a_reserved_tensor(free, second):
    chain = Chain(E4)
    whole = chain.reserve(4)
    assert whole == Resident(0, 4, None, E4)
    for g, s in enumerate((2.0, 4.0)):
        step = chain.run(free, {"rows": 2, "s": s}, {"x": X}, at={"y": whole.slice(2 * g, 2)})
        assert step.resident["y"].base_row == 2 * g
    out = chain.run(second, FOUR_ROWS, {"x": whole}).result.outputs["y"]
    np.testing.assert_array_equal(out, np.concatenate([X * 2, X * 4]))
    chain.release(whole)


def test_a_held_slice_outlives_a_write_to_the_rest_of_its_tensor(first, free, second):
    chain = Chain(E4)
    whole = chain.run(first, {"rows": 4, "s": 2.0}, {"x": X4}).resident["y"]  # rows 64..67
    kept = chain.hold(whole.slice(0, 2))
    chain.run(free, SCALE_2, {"x": X}, at={"y": 66, "x": 10})  # over rows 66..67
    with pytest.raises(ConfigurationError, match="no longer in XMEM"):
        chain.run(second, FOUR_ROWS, {"x": whole})
    out = chain.run(second, SCALE_TIMES_4, {"x": kept}).result.outputs["y"]
    np.testing.assert_array_equal(out, X4[:2] * 8)


def test_a_target_must_be_a_live_output_laid_out_as_the_step_writes_it(free):
    chain = Chain(E4)
    whole = chain.reserve(4)
    with pytest.raises(ConfigurationError, match="laid out"):
        chain.run(free, SCALE_2, {"x": X}, at={"y": whole.slice(0, 1)})
    with pytest.raises(ConfigurationError, match="must be an output"):
        chain.run(free, SCALE_2, {"x": X}, at={"x": whole.slice(0, 2)})
    with pytest.raises(ConfigurationError, match="no longer in XMEM"):
        chain.run(free, SCALE_2, {"x": X}, at={"y": Resident(200, 2, None, E4)})
    with pytest.raises(ConfigurationError, match="rows >= 1"):
        chain.reserve(0)


def test_a_scratch_region_on_a_held_resident_fails_before_it_runs(tmp_path, first):
    directory = _kernel(tmp_path, "scratchy")
    toml = (directory / "kernel.toml").read_text()
    toml = toml.replace("[abi]", "[scratch.t]\nshape = [1, 128]\n\n[abi]")
    (directory / "kernel.toml").write_text(
        toml.replace('s    = "CR5"', 's    = "CR5"\nt    = "CR6"')
    )
    scratchy = load_manifest(directory)
    chain = Chain(E4)
    chain.hold(chain.run(first, SCALE_2, {"x": X}).resident["y"])  # rows 64..65
    stats = chain.model.stats()
    with pytest.raises(PlanError, match=r"t \(rows 65..65\) overlaps held tensor"):
        chain.run(scratchy, SCALE_2, {"x": X}, at={"t": 65})
    assert chain.model.stats() == stats


def test_a_target_keeps_its_tensor_live_only_if_the_rest_is_unwritten(first, free, second):
    chain = Chain(E4)
    whole = chain.run(first, {"rows": 4, "s": 2.0}, {"x": X4}).resident["y"]  # rows 64..67
    step = chain.run(free, SCALE_TIMES_4, {"x": X}, at={"y": whole.slice(2, 2), "x": 64})
    with pytest.raises(ConfigurationError, match="no longer in XMEM"):
        chain.run(second, FOUR_ROWS, {"x": whole})  # x went over its rows 64..65
    out = chain.run(second, {"rows": 2, "s": 1.0}, {"x": step.resident["y"]}).result.outputs["y"]
    np.testing.assert_array_equal(out, X * 4)


def test_reserve_at_a_row_places_it_there_but_not_on_a_held_tensor(first):
    chain = Chain(E4)
    assert chain.reserve(3, at=10).base_row == 10
    chain.hold(chain.run(first, SCALE_2, {"x": X}).resident["y"])  # rows 64..65
    with pytest.raises(ConfigurationError, match="reach the held tensor"):
        chain.reserve(2, at=63)
    with pytest.raises(ConfigurationError, match="not a row"):
        chain.reserve(2, at=-1)


def test_one_resident_may_be_two_inputs_of_a_step(tmp_path, first):
    """x and r on the same rows: two reads of one tensor, no host copy."""
    directory = _kernel(tmp_path, "twice")
    toml = (directory / "kernel.toml").read_text()
    toml = toml.replace("[outputs.y]", '[inputs.r]\nshape = ["rows", 128]\n\n[outputs.y]')
    (directory / "kernel.toml").write_text(
        toml.replace('s    = "CR5"', 's    = "CR5"\nr    = "CR6"')
    )
    twice = load_manifest(directory)
    chain = Chain(E4)
    y = chain.run(first, SCALE_2, {"x": X}).resident["y"]
    out = chain.run(twice, SCALE_2, {"x": y, "r": y}).result.outputs["y"]
    np.testing.assert_array_equal(out, X * 4)


def test_reserve_counts_rows_in_the_chains_mode():
    chain = Chain(E4)
    rows = addressable_rows(ElementFormat.NX8)
    assert chain.reserve(rows, fmt=variant("e5")).rows == rows  # another NX8 type
    with pytest.raises(ConfigurationError, match="do not fit"):
        chain.reserve(1)
    with pytest.raises(ConfigurationError, match="not a variant of the chain's mode"):
        Chain(E4).reserve(1, fmt=variant("fp32"))


# --- the host between steps: read and write -------------------------------------------


def test_the_host_reads_a_resident_and_copies_it_to_row_0(first, second):
    chain = Chain(E4)
    y = chain.run(first, SCALE_2, {"x": X}).resident["y"]
    values = chain.read(y)
    np.testing.assert_array_equal(values, X * 2)
    copy = chain.write(values, at=0)
    assert copy == Resident(0, 2, None, E4, copy.step)
    out = chain.run(second, SCALE_TIMES_4, {"x": copy}).result.outputs["y"]
    np.testing.assert_array_equal(out, X * 8)
    assert chain.run(second, SCALE_TIMES_4, {"x": y}).result.halted  # the original is still live


def test_a_mutation_in_place_keeps_the_resident_live(first, second):
    chain = Chain(E4)
    y = chain.run(first, SCALE_2, {"x": X}).resident["y"]
    values = chain.read(y)
    values[1, 5] += 1
    assert chain.write(values, at=y) is y
    out = chain.run(second, SCALE_TIMES_4, {"x": y}).result.outputs["y"]
    np.testing.assert_array_equal(out, values * 4)


def test_a_host_write_makes_what_it_covers_stale_and_first_fits_around_the_live(first, second):
    chain = Chain(E4)
    y = chain.run(first, SCALE_2, {"x": X}).resident["y"]  # rows 64..65
    assert chain.write(np.zeros((70, 128))).base_row == 66  # rows 0..69 would cover y
    chain.write(np.zeros((1, 128)), at=65)
    with pytest.raises(ConfigurationError, match="no longer in XMEM"):
        chain.run(second, SCALE_TIMES_4, {"x": y})
    with pytest.raises(ConfigurationError, match="no longer in XMEM"):
        chain.read(y)


def test_a_host_write_cannot_reach_a_held_tensor_but_can_write_into_it(first):
    chain = Chain(E4)
    held = chain.hold(chain.run(first, SCALE_2, {"x": X}).resident["y"])  # rows 64..65
    with pytest.raises(ConfigurationError, match="reach the held tensor"):
        chain.write(np.zeros((2, 128)), at=63)
    chain.write(np.ones((1, 128)), at=held.slice(1, 1))
    np.testing.assert_array_equal(chain.read(held)[1], np.ones(128))


def test_a_row_is_128_elements_in_both_modes():
    fp32 = Chain("fp32")
    row = fp32.write(np.full((1, 128), 0.1))
    np.testing.assert_array_equal(fp32.read(row), np.full((1, 128), np.float32(0.1)))
    nx8 = Chain(E4)
    e5 = nx8.write(np.full((1, 128), 0.5), fmt=variant("e5"))  # another NX8 type
    np.testing.assert_array_equal(nx8.read(e5), np.full((1, 128), 0.5))


def test_an_nx8_round_trip_holds_the_variants_values():
    chain = Chain(E4)
    values = np.array([[1.0, -0.5, 3.0, 0.1] * 32])
    back = chain.read(chain.write(values))
    np.testing.assert_array_equal(back[0, :3], [1.0, -0.5, 3.0])
    assert back[0, 3] != 0.1 and abs(back[0, 3] - 0.1) < 0.01  # rounded to E4 at scale 2^1


def test_a_write_in_place_keeps_the_residents_layout(first):
    chain = Chain(E4)
    y = chain.run(first, SCALE_2, {"x": X}).resident["y"]
    values = chain.read(y)
    with pytest.raises(ConfigurationError, match="leave them out"):
        chain.write(values, at=y, fmt=variant("e5"))
    with pytest.raises(ConfigurationError, match="leave them out"):
        chain.write(values, at=y, pack="other")
    assert chain.write(values, at=y, fmt=E4) is y
    chain.write(values, at=0)
    chain.write(np.zeros((1, 128)), at=64)  # y goes stale
    with pytest.raises(ConfigurationError, match="no longer in XMEM"):
        chain.write(values, at=y)


def test_every_writer_numbers_its_tensors_apart(first):
    chain = Chain(E4)
    one = chain.write(np.zeros((2, 128)), at=64)
    two = chain.write(np.zeros((2, 128)), at=64)
    three = chain.run(first, SCALE_2, {"x": X}).resident["y"]  # rows 64..65 again
    assert len({one, two, three}) == 3
    assert [one.step, two.step, three.step] == [0, 1, 2]


@pytest.mark.parametrize(
    ("values", "at", "match"),
    [
        (np.zeros((2, 64)), None, "take a"),
        (np.zeros(128), None, "take a"),
        (np.full((1, 128), np.nan), None, "not all finite"),
        (np.zeros((1, 128)), -1, "not a row"),
        (np.zeros((1, 128)), addressable_rows(ElementFormat.NX8), "run past XMEM"),
    ],
)
def test_a_host_write_takes_whole_finite_rows(values, at, match):
    with pytest.raises(ConfigurationError, match=match):
        Chain(E4).write(values, at=at)
