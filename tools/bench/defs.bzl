"""A binary built for benchmarking, whatever the command line's build flags (#353)."""

def _bench_build_impl(_settings, _attr):
    return {
        # Optimised Rust: rules_rust builds -c fastbuild at opt-level 0.
        "//command_line_option:compilation_mode": "opt",
        # The Python prototyping fast paths, which a process may only select in
        # a prototyping build (ipu_emu.prototyping); the same switch as
        # --define=ipu_proto=1, which a transition cannot set (//:prototyping_set).
        # Each run then picks its backend and mode itself (ipu_bench.backends).
        "//:prototyping_setting": True,
    }

_bench_build = transition(
    implementation = _bench_build_impl,
    inputs = [],
    outputs = [
        "//command_line_option:compilation_mode",
        "//:prototyping_setting",
    ],
)

def _bench_binary_impl(ctx):
    binary = ctx.attr.binary[0]
    executable = ctx.actions.declare_file(ctx.label.name)
    ctx.actions.symlink(
        output = executable,
        target_file = binary[DefaultInfo].files_to_run.executable,
        is_executable = True,
    )
    runfiles = ctx.runfiles(files = [executable]).merge(binary[DefaultInfo].default_runfiles)
    return [DefaultInfo(executable = executable, runfiles = runfiles)]

bench_binary = rule(
    implementation = _bench_binary_impl,
    doc = """`binary` built with -c opt and --define=ipu_proto=1, so one
    `bazel run` (no --config) measures optimised Rust, Python faithful and
    Python prototyping in one process tree.""",
    executable = True,
    attrs = {
        "binary": attr.label(cfg = _bench_build, executable = True, mandatory = True),
        "_allowlist_function_transition": attr.label(
            default = "@bazel_tools//tools/allowlists/function_transition_allowlist",
        ),
    },
)
