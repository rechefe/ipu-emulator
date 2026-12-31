"""One query schema per op (``kernels/query_schemas.toml``, ipu_harness.schemas):
a kernel of a scheduled op declares the schema's parameters, adds none a query
must give, and uses none of the retired names. The kernel tree holds to it."""

from __future__ import annotations

from pathlib import Path

import pytest

from ipu_emu.errors import ConfigurationError
from ipu_harness.manifest import load_manifest
from ipu_harness.registry import Registry, default_registry, kernel_tree
from ipu_harness.schemas import SCHEMAS_NAME, load_schemas, violations

SCHEMA = """\
[widget]
params = { n = "int", scale = "int", fast = "bool" }
aliases = { count = "n", size = "n" }
"""

KERNEL = """\
[kernel]
op = "widget"
formats = ["fp32"]

[params]
{params}

[inputs.x]
shape = ["n", 128]

[outputs.y]
shape = ["n", 128]

[abi]
x = "CR2"
y = "CR3"

[cases.default]
n = 1
"""

GOOD = (
    'n     = { type = "int", min = 1 }\n'
    'scale = { type = "int", default = 1 }\n'
    'fast  = { type = "bool", default = false }'
)


def write(root: Path, name: str, params: str, *, family: str = "f") -> Path:
    directory = root / family / name
    directory.mkdir(parents=True)
    (directory / f"{name}.asm").write_text("HALT ;;\n")
    (directory / "kernel.toml").write_text(KERNEL.format(params=params))
    return directory


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / SCHEMAS_NAME).write_text(SCHEMA)
    return tmp_path


def found(tree: Path, params: str) -> list[str]:
    schemas = load_schemas(tree)
    return violations(load_manifest(write(tree, "k", params)), schemas)


def test_a_kernel_that_declares_the_schema_keeps_it(tree):
    assert found(tree, GOOD) == []


def test_a_kernel_may_add_parameters_no_query_must_give(tree):
    extra = GOOD + '\nbias = { type = "bool" }\nfpb = { type = "int", default = 28 }'
    assert found(tree, extra) == []


def test_a_query_required_parameter_outside_the_schema_is_named(tree):
    (problem,) = found(tree, GOOD + '\nbias = { type = "bool", query_required = true }')
    assert "bias is query_required" in problem


def test_a_retired_name_is_named_with_its_replacement(tree):
    (problem,) = found(tree, GOOD + '\ncount = { type = "int", default = 1 }')
    assert "count" in problem and "calls this n" in problem


def test_a_missing_schema_parameter_and_a_wrong_type_are_named(tree):
    problems = found(tree, 'n = { type = "float" }\nscale = { type = "int", default = 1 }')
    assert any("n is float" in p for p in problems)
    assert any("fast is not declared" in p for p in problems)


def test_an_op_without_a_schema_is_not_checked(tree):
    (tree / SCHEMAS_NAME).write_text(SCHEMA.replace("[widget]", "[other]"))
    assert found(tree, GOOD + '\nm = { type = "int", query_required = true }') == []


def test_a_bad_schema_file_is_a_configuration_error(tmp_path):
    (tmp_path / SCHEMAS_NAME).write_text('[widget]\nparams = { n = "integer" }\n')
    with pytest.raises(ConfigurationError, match="not one of"):
        load_schemas(tmp_path)


def test_the_registry_keeps_a_violating_kernel_out_of_routing(tree):
    write(tree, "good", GOOD)
    write(tree, "bad", GOOD + '\ncount = { type = "int", default = 1 }')
    registry = Registry.load(tree)
    assert set(registry.manifests) == {"good"}
    ((path, error),) = registry.invalid.items()
    assert path.parent.name == "bad" and "leaves the widget query schema" in str(error)


def test_every_kernel_of_the_tree_keeps_its_ops_schema():
    schemas = load_schemas(kernel_tree())
    assert {"conv2d", "dwconv2d"} <= set(schemas)
    registry = default_registry()
    assert not registry.invalid, registry.invalid
    for manifest in (*registry.manifests.values(), *registry.templates.values()):
        assert violations(manifest, schemas) == [], manifest.name


def test_the_conv_ops_have_no_kernel_under_a_retired_name():
    schemas = load_schemas(kernel_tree())
    registry = default_registry()
    for op in ("conv2d", "dwconv2d"):
        kernels = registry.kernels(op)
        assert kernels, op
        for kernel in kernels:
            assert not set(kernel.params) & set(schemas[op].aliases), kernel.name
