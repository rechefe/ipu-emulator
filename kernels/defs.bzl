"""ipu_kernel: the Bazel macro that declares one kernel (E06-13).

    load("//kernels:defs.bzl", "ipu_kernel")

    ipu_kernel()

in kernels/<family>/<name>/BUILD.bazel, a folder that holds <name>.asm,
kernel.toml and the files they name (reference.py, data/, test_*.py). It
declares:

* :<name>: `bazel test` runs every default-tier case in every format it runs in
  (`test_case[<case>-<format>]`), held to the golden archive below, without
  PyTorch; `bazel run` runs one declared case through the CLI
  (`-- --case NAME --format FMT ...`), held to the same archive.
* :<name>_nightly: the cases with `tier = "nightly"` (Q73): size enormous,
  so the default tier skips it and `--config=full` (the nightly run) runs it.
* :<name>_goldens, :<name>_nightly_goldens: each tier's golden archive
  (ipu_harness.goldens, #341): the PyTorch reference's outputs for every case
  in every format. A torch-free :<name>[_nightly]_request action in front of
  each writes what the reference is given (each case's inputs as XMEM holds
  them, and its parameters); Bazel reruns PyTorch only when those bytes, the
  folder's Python (reference.py), the shared references or PyTorch change.
  Build outputs, never checked in. Tagged manual: `bazel test //...` builds an
  archive only for a test it builds (.bazelrc builds no nightly test outside
  --config=full).
* :<name>_tests: the folder's own test_*.py, with PyTorch (they may call it,
  or chain kernels whose goldens run in-process), when it has any.
* :run: `bazel run :run -- ...`: any run, the reference in-process
  (PyTorch): `--input` files, and cases the archive does not hold.
* :all: :<name> and :<name>_tests, which the family's :all lists.
* :assemble_<name>: <name>.bin, the default case's program in its first
  format (ipu_harness.kernel_bin), which E07 compares with the E02 asm digest.
* :<name>_files: the folder's files, which //kernels:tree joins.

A family's variants are entries of kernels/<family>/registry.toml over a
template folder, an ordinary ipu_kernel() folder (E06-17):

    load("//kernels:defs.bzl", "ipu_kernel_family")
    load(":registry.bzl", "ENTRIES")

    ipu_kernel_family(entries = ENTRIES)

declares :<entry>, :<entry>_nightly, their golden archives, :<entry>_run and
:assemble_<entry> for each entry, as ipu_kernel() does for a folder, and
:registry_bzl_test, which fails when registry.bzl (written by
`bazel run //kernels:update_registry_bzl`) is stale.

A family folder's own test_*.py (cross-kernel conformance, datapath and
routing tests) run as :tests.
"""

load("@ipu_deps//:requirements.bzl", "requirement")
load("@rules_python//python:defs.bzl", "py_binary", "py_library", "py_test")
load("@rules_python_pytest//python_pytest:defs.bzl", "py_pytest_test")
load("//tools:lint.bzl", "ruff_test")
load(":families.bzl", "FAMILY_DEPS", "KERNELS")
load(":golden_graph.bzl", "golden_action_graph")

_ENTRY = "//src/ipu-harness:src/ipu_harness/kernel_test.py"
_PYTEST_SHIM = "@rules_python_pytest//python_pytest:pytest_shim.py"
_REGISTRY_BZL = "//src/ipu-harness:src/ipu_harness/registry_bzl.py"
_KERNEL_BIN = "//src/ipu-harness:kernel_bin"
_GOLDENS = "//src/ipu-harness:src/ipu_harness/goldens.py"
_GOLDEN_EVALUATE = "//src/ipu-harness:golden_evaluate"

def _execpath(kernel):
    return kernel.replace("$(rootpath ", "$(execpath ")

def _golden_targets(target, tier, kernel, data, reference, family, run):
    """:<target>_request and :<target>_goldens: the golden archive of one tier.

    Args:
        target: :<name> or :<name>_nightly, whose archive this is.
        tier: the case tier.
        kernel: the kernel, as _kernel_targets takes it.
        data: the files the kernel reads (the request's inputs).
        reference: the kernel folder's Python: the reference the archive's
            action loads (the only kernel files it reads).
        family: the family package, whose :golden_request the request
            action runs (the golden action runs _GOLDEN_EVALUATE, which
            carries the shared references and nothing of the family).
        run: the label of the kernel's :run, for the message of a run the
            archive does not hold.
    """
    request_tool = "//%s:golden_request" % family
    native.genrule(
        name = target + "_request",
        srcs = data,
        outs = [target + ".request.zip"],
        tools = [request_tool],
        cmd = "$(execpath %s) %s %s %s $@" % (request_tool, _execpath(kernel), tier, run),
        tags = ["manual"],
        visibility = ["//visibility:public"],
    )
    native.genrule(
        name = target + "_goldens",
        srcs = [":" + target + "_request"] + reference,
        outs = [target + ".goldens.zip"],
        tools = [_GOLDEN_EVALUATE],
        cmd = "$(execpath %s) $(execpath :%s_request) $@" % (_GOLDEN_EVALUATE, target),
        tags = ["manual"],
        visibility = ["//visibility:public"],
    )

def _kernel_targets(name, kernel, data, deps, size, shard_count, reference, family, run, run_deps = []):
    """:<name> (the default tier), :<name>_nightly, their golden archives,
    :assemble_<name> and the torch-enabled `run`.

    Args:
        name: the kernel's name.
        kernel: the kernel, by its files' $(rootpath): kernel.toml, or
            <registry.toml>::<entry> (kernel_test.py's first argument).
        data: the files the kernel reads.
        deps: the tests' libraries, without PyTorch.
        size: the test size of :<name>.
        shard_count: shards of :<name> and :<name>_nightly.
        reference: the kernel folder's Python, which the golden actions load.
        family: the family package.
        run: the name of the torch-enabled target that runs the CLI.
        run_deps: more libraries of `run` only (a family's extra_deps): the
            torch-free :<name> and :<name>_nightly never get them, so a
            library that brings PyTorch cannot reach the tests that must run
            without it.
    """
    native.genrule(
        name = "assemble_" + name,
        srcs = data,
        outs = [name + ".bin"],
        tools = [_KERNEL_BIN],
        cmd = "$(execpath %s) %s $@" % (_KERNEL_BIN, _execpath(kernel)),
        visibility = ["//visibility:public"],
    )
    run_label = "//%s:%s" % (native.package_name(), run)
    for target, tier, target_size, tags in [
        (name, "default", size, []),
        (name + "_nightly", "nightly", "enormous", ["nightly"]),
    ]:
        _golden_targets(target, tier, kernel, data, reference, family, run_label)
        py_test(
            name = target,
            srcs = [_ENTRY, _PYTEST_SHIM],
            main = _ENTRY,
            args = [kernel, "$(location " + _PYTEST_SHIM + ")", tier, "$(rootpath :%s_goldens)" % target],
            data = data + [":%s_goldens" % target],
            deps = deps,
            legacy_create_init = False,
            size = target_size,
            shard_count = shard_count,
            tags = tags,
            visibility = ["//visibility:public"],
        )
    py_binary(
        name = run,
        srcs = [_ENTRY],
        main = _ENTRY,
        args = [kernel, "-", "default", "-"],
        data = data,
        deps = deps + [requirement("torch")] + run_deps,
        legacy_create_init = False,
    )

def _test_deps(family_package):
    """The libraries of a kernel's torch-free targets."""
    return [
        "//" + family_package + ":lib",
        "//src/ipu-harness:kernel_test_lib",
        requirement("pytest"),
    ]

def ipu_kernel(name = None, extra_deps = [], size = "large", shard_count = None, uses = []):
    """Declare kernel `name` from its folder.

    Args:
        name: the kernel's name; default the folder's (the last path component).
        extra_deps: libraries the folder's test_*.py import (:<name>_tests only).
        size: the test size of :<name> and :<name>_tests (kernels run in the
            emulator).
        shard_count: shards of :<name>, :<name>_nightly and :<name>_tests; set
            it for a kernel with more than about 60 case x format runs, so a
            shard keeps inside the CI budget (Starlark cannot read kernel.toml
            to count them).
        uses: kernels of the same family whose files this one reads, by
            folder name: a stages hook that runs their programs (E06-14:
            `ctx.run_stage("../<kernel>/<any>.asm")`), or a pack or test module
            it loads by path. Their files become this kernel's data. Another
            family's code is used through FAMILY_DEPS, never here.
    """
    name = name or native.package_name().rpartition("/")[2]
    files = native.glob(
        ["**"],
        exclude = ["BUILD.bazel", "BUILD", "**/__pycache__/**", "**/*.pyc"],
    )
    native.filegroup(
        name = name + "_files",
        srcs = files,
        visibility = ["//visibility:public"],
    )
    # The folder's Python but its tests: the reference a golden action loads
    # (with gen.py and pack.py, which it does not read but cannot tell apart).
    own_tests = native.glob(["test_*.py"], allow_empty = True)
    native.filegroup(
        name = name + "_py",
        srcs = native.glob(["**/*.py"], exclude = ["**/test_*.py"], allow_empty = True),
        visibility = ["//visibility:public"],
    )
    # The family is the parent package. Its library and files only (E06-18):
    # editing another family's kernel reruns none of these tests. `uses` adds a
    # same-family kernel's files (E06-14 stages).
    family = native.package_name().rpartition("/")[0]
    data = files + ["//" + family + ":files"] + [
        "//" + family + "/" + used + ":" + used + "_files"
        for used in uses
    ]
    # The folder's Python (reference.py, test_*.py), in //kernels:lint; a
    # template whose reference is a shared op may have none (E07-02).
    ruff_test(name = "ruff", srcs = native.glob(["**/*.py"], allow_empty = True))
    kernel = "$(rootpath kernel.toml)"
    deps = _test_deps(family)
    _kernel_targets(name, kernel, data, deps, size, shard_count, [":" + name + "_py"], family, "run")
    if own_tests:
        py_test(
            name = name + "_tests",
            srcs = [_ENTRY, _PYTEST_SHIM],
            main = _ENTRY,
            args = [kernel, "$(location " + _PYTEST_SHIM + ")", "own", "-"],
            data = data,
            deps = deps + [requirement("torch")] + extra_deps,
            legacy_create_init = False,
            size = size,
            shard_count = shard_count,
        )
    native.test_suite(
        name = "all",
        tests = [":" + name] + ([":" + name + "_tests"] if own_tests else []),
        visibility = ["//visibility:public"],
    )

def ipu_kernel_family(
        entries = [],
        kernels_lib = None,
        extra_deps = [],
        size = "large",
        shard_count = {},
        tests_tree = False,
        tests_size = "medium",
        tests_shard_count = None,
        tests_nightly_shard_count = None,
        tests_data = []):
    """Declare one family, //kernels/<family> (E06-18), and its registry entries (E06-17).

    * :lib: the family's Python, ipu_kernels.<family> (packs, stages, layer
      adapters: //src/ipu-kernels:ipu_kernels_<family>), on the harness,
      the shared ipu_kernels code and the :lib of each family FAMILY_DEPS lists.
    * :files: its shared files (*.asm, *.asm.j2 macros, registry.toml, *.npy,
      and any *.py the harness loads by path), with the :files of each family
      it uses.
    * :all: every kernel test of the family (the manifest's family suite):
      each kernel's :all (its cases and its folder's tests), its entries'
      and :tests.
    * :golden_request: the tool of its kernels' request actions
      (ipu_harness.goldens), on :lib: the family's packs and generators.
    * :tests: the family folder's own test_*.py (conformance, datapath and
      routing tests across its kernels), when it has any: pytest, with the
      family's :lib and :files and every kernel's and template's files, so
      `Registry.load(kernel_tree(), families=[<family>])` sees the family.
      With tests_tree, also the whole kernel tree (//kernels:all_kernels), for
      a test that routes across families or calls ipu_harness.query.main;
      then an edit to any kernel reruns it. tests_data adds files it reads
      (a docs page whose tables it checks).
    * :tests_nightly: the family folder's test_full_*.py (whole model layers,
      minutes each), as :tests but size enormous and tagged nightly, so the
      default tier skips them and `--config=full` (the nightly run) runs them.
    * :ruff: lint over its Python.
    * :<entry>, :<entry>_nightly, :assemble_<entry> for each registry entry,
      and :registry_bzl_test when it has entries.

    Args:
        entries: ENTRIES of the family's registry.bzl ({"name", "template"} each).
        kernels_lib: the family's ipu_kernels library; default
            //src/ipu-kernels:ipu_kernels_<family>. A fixture family
            outside kernels/ names the shared one.
        extra_deps: libraries the family's :tests import, and the entries'
            torch-enabled :<entry>_run (never the torch-free :<entry> and
            :<entry>_nightly, which hold the runs to the golden archive).
        size: the test size of each :<entry>, as ipu_kernel()'s.
        shard_count: shards of :<entry> and :<entry>_nightly, by entry name,
            for an entry with more than about 60 case x format runs.
        tests_tree: give :tests the whole kernel tree, not only the family's.
        tests_size: the test size of :tests.
        tests_shard_count: shards of :tests (pytest_shard_plugin splits the collected tests).
        tests_nightly_shard_count: shards of :tests_nightly.
        tests_data: more data of :tests.
    """
    package = native.package_name()
    family = package.rpartition("/")[2]
    uses = FAMILY_DEPS.get(family, [])
    py_library(
        name = "lib",
        deps = [
            "//src/ipu-harness:ipu_harness_lib",
            kernels_lib or "//src/ipu-kernels:ipu_kernels_" + family,
        ] + ["//kernels/" + other + ":lib" for other in uses],
        visibility = ["//visibility:public"],
    )
    # The request actions' tool (ipu_kernel()): the family's own code only, so
    # editing another family's reruns none of its requests.
    py_binary(
        name = "golden_request",
        srcs = [_GOLDENS],
        main = _GOLDENS,
        deps = [":lib"],
        legacy_create_init = False,
        visibility = ["//visibility:public"],
    )
    # The family's own tests are linted, not data: editing one reruns only :tests.
    # test_full_*.py run whole model layers and take minutes each: the nightly
    # tier's :tests_nightly.
    full_tests = native.glob(["test_full_*.py"], allow_empty = True)
    family_tests = native.glob(["test_*.py"], exclude = full_tests, allow_empty = True)
    py = native.glob(["*.py"], exclude = family_tests + full_tests, allow_empty = True)
    native.filegroup(
        name = "files",
        srcs = native.glob(["*.asm", "*.asm.j2", "registry.toml", "*.npy"], allow_empty = True) + py +
               ["//kernels/" + other + ":files" for other in uses],
        visibility = ["//visibility:public"],
    )
    # A template is also one of the family's KERNELS: list each folder once.
    folders = {k: None for k in KERNELS.get(family, []) + [e["template"] for e in entries]}
    for target, srcs, test_size, shards, tags in [
        ("tests", family_tests, tests_size, tests_shard_count, []),
        ("tests_nightly", full_tests, "enormous", tests_nightly_shard_count, ["nightly"]),
    ]:
        if not srcs:
            continue
        py_pytest_test(
            name = target,
            srcs = srcs,
            data = [":files"] + ["//%s/%s:%s_files" % (package, k, k) for k in sorted(folders.keys())] + tests_data,
            deps = _test_deps(package) + [requirement("torch")] + (["//kernels:all_kernels"] if tests_tree else []) + extra_deps +
                   (["//tools:pytest_shard_plugin"] if shards else []),
            args = ["-p", "pytest_shard_plugin"] if shards else [],
            size = test_size,
            shard_count = shards,
            tags = tags,
            legacy_create_init = False,
        )
    native.test_suite(
        name = "all",
        tests = ["//%s/%s:all" % (package, kernel) for kernel in KERNELS.get(family, [])] +
                [":" + entry["name"] for entry in entries] + ([":tests"] if family_tests else []),
        visibility = ["//visibility:public"],
    )
    ruff_test(name = "ruff", srcs = py + family_tests + full_tests)
    if not entries:
        return
    templates = sorted({entry["template"]: None for entry in entries}.keys())
    py_test(
        name = "registry_bzl_test",
        srcs = [_REGISTRY_BZL],
        main = _REGISTRY_BZL,
        args = ["check", "$(rootpath registry.toml)", "$(rootpath registry.bzl)"],
        data = ["registry.toml", "registry.bzl"] + ["//%s/%s:%s_files" % (package, t, t) for t in templates],
        deps = ["//src/ipu-harness:ipu_harness_lib"],
        legacy_create_init = False,
        size = "small",
    )
    # Reading registry.toml checks every entry's template folder, so each
    # entry's data holds every template's files (E07-02), not only its own.
    template_files = ["//%s/%s:%s_files" % (package, t, t) for t in templates]
    for entry in entries:
        name = entry["name"]
        template = entry["template"]
        _kernel_targets(
            name,
            "$(rootpath registry.toml)::" + name,
            ["registry.toml", ":files"] + template_files,
            _test_deps(package),
            size,
            shard_count.get(name),
            ["//%s/%s:%s_py" % (package, template, template)],
            package,
            name + "_run",
            run_deps = extra_deps,
        )

def _label(kernel, target):
    return "//kernels/" + kernel + ":" + target

def _add(targets, name, target):
    if name in targets:
        fail("ipu_kernel_tree: two kernels are named %s (%s and %s)" % (name, targets[name]["dir"], target["dir"]))
    targets[name] = target

def ipu_kernel_tree(registries = {}):
    """Declare //kernels' :tree (every family's and kernel's files), :all_kernels
    (the tree, with every family library), :kernel_targets (JSON), :lint and
    :golden_actions (every golden and request action's inputs, as JSON:
    kernels/golden_graph.bzl), from KERNELS (kernels/families.bzl) and the
    families' registry entries.

    Args:
        registries: ENTRIES of each family's registry.bzl, by family name
            (E06-17); //src/ipu-harness:test_kernel_tree checks it names
            every registry.toml and its entries.
    """
    kernels = [family + "/" + name for family in KERNELS for name in KERNELS[family]]
    native.filegroup(
        name = "tree",
        srcs = ["BUILD.bazel"] + [_label(k, k.rpartition("/")[2] + "_files") for k in kernels] +
               ["//kernels/" + family + ":files" for family in KERNELS],
        visibility = ["//visibility:public"],
    )
    # For the registry-wide users only (the query, the manifest, the tree tests).
    py_library(
        name = "all_kernels",
        data = [":tree"],
        deps = ["//kernels/" + family + ":lib" for family in KERNELS],
        visibility = ["//visibility:public"],
    )
    targets = {}
    families = {}
    for kernel in kernels:
        name = kernel.rpartition("/")[2]
        label = _label(kernel, name)
        families.setdefault(kernel.rpartition("/")[0], []).append(label)
        _add(targets, name, {
            "dir": "kernels/" + kernel,
            "family": kernel.rpartition("/")[0],
            # The torch-enabled CLI (#341): what the editor's Run and Debug
            # run with `-- --case NAME ...`, which may change the inputs.
            "run": _label(kernel, "run"),
            "test": label,
            "nightly": label + "_nightly",
        })
    for family, entries in registries.items():
        for entry in entries:
            label = "//kernels/%s:%s" % (family, entry["name"])
            families.setdefault(family, []).append(label)
            _add(targets, entry["name"], {
                "dir": "kernels/%s/%s" % (family, entry["template"]),
                "family": family,
                "registry": "kernels/%s/registry.toml" % family,
                "template": entry["template"],
                "run": label + "_run",
                "test": label,
                "nightly": label + "_nightly",
            })
    golden_action_graph(
        name = "golden_actions",
        targets = [
            target["test"] + suffix
            for target in targets.values()
            for suffix in ["_request", "_goldens", "_nightly_request", "_nightly_goldens"]
        ],
        tools = [_GOLDEN_EVALUATE],
        torch_free = [target[tier] for target in targets.values() for tier in ["test", "nightly"]],
        testonly = True,  # torch_free names the kernel tests
        visibility = ["//visibility:public"],
    )
    # :lint: every kernel's and family's ruff_test and //kernels' own, listed in //tools:lint.
    native.test_suite(
        name = "lint",
        tests = [":ruff"] + [_label(k, "ruff") for k in kernels] +
                ["//kernels/" + family + ":ruff" for family in KERNELS],
        tags = ["lint"],
    )
    content = json.encode_indent(
        {
            "kernels": targets,
            "families": {family: {"suite": "//kernels/" + family + ":all"} for family in families},
            "query": "//kernels:query",
        },
        indent = "  ",
    )
    native.genrule(
        name = "kernel_targets",
        outs = ["kernel_targets.json"],
        visibility = ["//visibility:public"],
        cmd = "cat > $@ <<'IPU_KERNEL_TARGETS'\n" + content + "\nIPU_KERNEL_TARGETS\n",
    )
