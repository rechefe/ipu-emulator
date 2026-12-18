"""Editing one kernel reruns that kernel's golden (PyTorch) action and no other's (#341).

Bazel reruns an action when one of its inputs changes. ``:golden_actions``
holds every golden and request action's inputs as Bazel analyses them
(``kernels/golden_graph.bzl``); ``:kernel_targets`` each kernel's folder. A
kernel's golden action reads its own folder's Python (``reference.py``) and its
own request, nothing else of the tree; so an edit to ``reference.py`` reruns
that kernel's golden action (and its registry entries', whose folder it is),
and an edit to ``kernel.toml`` reruns the request actions of the kernels that
read the folder, whose golden actions rerun only when the request's bytes
change (``src/ipu-harness/test/test_goldens.py``: they change with the cases'
inputs and parameters only).

The golden actions' tool (``//src/ipu-harness:golden_evaluate``) carries
PyTorch and the shared references, and no family's code: were it to carry a
family's, an edit to that family would rerun every golden action. The request
and golden targets are ``manual``, so ``bazel test //...`` builds a tier's
archive only for a test it builds (``.bazelrc`` builds no nightly test outside
``--config=full``), and no torch-free kernel test carries PyTorch.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import pytest

KERNELS = json.loads(Path(os.environ["KERNEL_TARGETS"]).read_text())["kernels"]
_JSON = json.loads(Path(os.environ["GOLDEN_ACTIONS"]).read_text())
GRAPH = {label.lstrip("@"): actions for label, actions in _JSON["actions"].items()}
TAGS = {label.lstrip("@"): tags for label, tags in _JSON["tags"].items()}
IMPORTS = {label.lstrip("@"): paths for label, paths in _JSON["imports"].items()}
TEST_TAGS = {label.lstrip("@"): tags for label, tags in _JSON["test_tags"].items()}
TOOL_SOURCES = {label.lstrip("@"): paths for label, paths in _JSON["tool_sources"].items()}
TOOL = "//src/ipu-harness:golden_evaluate"
TIERS = ("", "_nightly")


def _package(label: str) -> str:
    return label.removeprefix("//").partition(":")[0]


def _action(label: str) -> dict:
    [action] = [a for a in GRAPH[label] if a["mnemonic"] == "Genrule"]
    return action


def _tree(paths: list[str]) -> list[str]:
    return [p for p in paths if p.startswith("kernels/")]


def _goldens() -> list[tuple[str, str, dict]]:
    """(kernel, tier suffix, golden action) of every kernel target."""
    return [
        (name, tier, _action(f"{kernel['test']}{tier}_goldens"))
        for name, kernel in KERNELS.items()
        for tier in TIERS
    ]


def test_every_kernel_target_has_a_golden_and_a_request_action():
    assert len(GRAPH) == 4 * len(KERNELS)
    for kernel in KERNELS.values():
        for tier in TIERS:
            assert _action(f"{kernel['test']}{tier}_request")
            assert _action(f"{kernel['test']}{tier}_goldens")


@pytest.mark.parametrize(("name", "tier", "action"), _goldens(), ids=lambda v: str(v)[:40])
def test_a_golden_action_reads_its_folders_python_and_its_own_request(name, tier, action):
    kernel = KERNELS[name]
    folder = kernel["dir"] + "/"
    for path in _tree(action["sources"]):
        assert path.startswith(folder), f"{name}{tier}: reads {path}, outside {folder}"
        assert path.endswith(".py") and not Path(path).name.startswith("test_"), path
    request = f"{_package(kernel['test'])}/{name}{tier}.request.zip"
    assert _tree(action["generated"]) == [request]


def test_an_edit_to_a_kernel_folder_reruns_only_its_golden_actions():
    readers: dict[str, set[str]] = defaultdict(set)
    for name, tier, action in _goldens():
        for path in _tree(action["sources"]):
            readers[path].add(name + tier)
    assert readers, "no golden action reads a kernel's reference"
    for path, names in readers.items():
        folder = str(Path(path).parent)
        while folder not in {k["dir"] for k in KERNELS.values()}:
            folder = str(Path(folder).parent)
        # The folder's kernel and the registry entries over it (it is their template).
        owners = {n + t for n, k in KERNELS.items() if k["dir"] == folder for t in TIERS}
        assert names == owners, path


def test_the_golden_tool_carries_torch_and_the_shared_references_only():
    # The tool's first-party Python, transitively: its own harness modules and
    # the shared references (ipu_kernels.reference.ops), nothing of a family,
    # a pack or the rest of the harness. Each is an input of every golden
    # action, so an edit to one reruns them all.
    sources = TOOL_SOURCES[TOOL]
    harness = "src/ipu-harness/src/ipu_harness/"
    own = {
        "__init__.py",
        "_golden_files.py",
        "_plugins.py",
        "_reference_call.py",
        "golden_evaluate.py",
    }
    assert {Path(p).name for p in sources if p.startswith(harness)} == own
    references = "src/ipu-kernels/src/ipu_kernels/"
    assert any(p.startswith(references + "reference/ops/") for p in sources)
    for path in sources:
        if path.startswith(harness):
            assert Path(path).name in own, path
            continue
        assert path.startswith(references), f"the golden tool carries {path}"
        rest = path.removeprefix(references)
        assert rest in {"__init__.py", "reference/__init__.py"} or (
            rest.startswith("reference/ops/") and rest.count("/") == 2
        ), f"the golden tool carries {path}"
    for _, _, action in _goldens():
        assert not [p for p in action["sources"] if p.startswith("kernels/") and "/test_" in p]
    assert any(p.endswith("_torch/site-packages") for p in IMPORTS[TOOL])


def test_request_and_golden_targets_are_manual():
    assert len(TAGS) == len(GRAPH)
    for label, tags in TAGS.items():
        assert "manual" in tags, f"{label}: tag it manual, or bazel test //... builds it"


def test_bazel_test_builds_no_nightly_golden_outside_the_full_config():
    # A request or golden target is built only for a test that is (manual), and
    # .bazelrc's test command builds no nightly-tagged test: so the default
    # tier (bazel test //...) runs PyTorch on no nightly case. --config=full
    # replaces the filter (build:full) and builds them all.
    for kernel in KERNELS.values():
        assert "nightly" in TEST_TAGS[kernel["nightly"]], kernel["nightly"]
        assert "nightly" not in TEST_TAGS[kernel["test"]], kernel["test"]
    rc = [line.split() for line in Path(os.environ["BAZELRC"]).read_text().splitlines()]
    assert ["test", "--build_tag_filters=-nightly"] in rc
    full = [words for words in rc if words and words[0] == "build:full"]
    assert ["build:full", "--build_tag_filters=-docs"] in full


def test_no_torch_free_kernel_test_carries_torch():
    tests = {k[tier] for k in KERNELS.values() for tier in ("test", "nightly")}
    assert tests <= IMPORTS.keys()
    for label in tests:
        torch = [p for p in IMPORTS[label] if p.endswith("_torch/site-packages")]
        assert not torch, f"{label}: carries {torch}"


def test_a_request_action_reads_no_other_familys_kernels():
    # Its family's folder, and the shared files (no kernel folder's) of the
    # families its family uses (FAMILY_DEPS).
    for name, kernel in KERNELS.items():
        family = f"kernels/{kernel['family']}/"
        for tier in TIERS:
            sources = _tree(_action(f"{kernel['test']}{tier}_request")["sources"])
            assert f"{kernel['dir']}/kernel.toml" in sources
            outside = [p for p in sources if not p.startswith(family) and len(Path(p).parts) > 3]
            assert not outside, f"{name}{tier}: reads {outside[:3]}"
