"""golden_action_graph: the inputs of every kernel's golden actions, as JSON (#341).

//kernels:test_golden_actions reads it to check that an edit to one kernel's
files reruns that kernel's golden (PyTorch) action and no other's: the action
graph, as Bazel analyses it, not as the macro means it. It also holds each
golden and request target's tags (they must be `manual`, so `bazel test //...`
builds a tier's goldens only for a test it builds), the Python import paths of
the golden actions' tool and of every torch-free kernel test (PyTorch must be
in the first and in none of the others), and the tool's own Python sources
(the shared references and its own harness modules, no family's code).
"""

load("@rules_python//python:py_info.bzl", "PyInfo")

GoldenActionsInfo = provider(
    doc = "The inputs of a target's actions in the main repository.",
    fields = {
        "actions": "list of {mnemonic, sources, generated}",
        "tags": "the target's tags",
    },
)

def _inputs_aspect_impl(target, ctx):
    actions = []
    for action in target.actions:
        sources = []
        generated = []
        for f in action.inputs.to_list():
            if f.owner == None or f.owner.workspace_name != "":
                continue
            if f.is_source:
                sources.append(f.short_path)
            elif f.short_path.startswith("kernels/") or f.short_path.startswith("src/ipu-harness/test/"):
                generated.append(f.short_path)
        actions.append({
            "mnemonic": action.mnemonic,
            "sources": sorted(sources),
            "generated": sorted(generated),
        })
    return [GoldenActionsInfo(actions = actions, tags = sorted(ctx.rule.attr.tags))]

_inputs_aspect = aspect(implementation = _inputs_aspect_impl)

TagsInfo = provider(doc = "A target's tags.", fields = {"tags": "sorted list"})

def _tags_aspect_impl(target, ctx):
    return [TagsInfo(tags = sorted(ctx.rule.attr.tags))]

_tags_aspect = aspect(implementation = _tags_aspect_impl)

def _golden_action_graph_impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".json")
    graph = {"actions": {}, "tags": {}, "imports": {}, "test_tags": {}, "tool_sources": {}}
    for target in ctx.attr.targets:
        graph["actions"][str(target.label)] = target[GoldenActionsInfo].actions
        graph["tags"][str(target.label)] = target[GoldenActionsInfo].tags
    for target in ctx.attr.tools + ctx.attr.torch_free:
        graph["imports"][str(target.label)] = sorted(target[PyInfo].imports.to_list())
    for target in ctx.attr.tools:
        graph["tool_sources"][str(target.label)] = sorted([
            f.short_path
            for f in target[PyInfo].transitive_sources.to_list()
            if f.owner != None and f.owner.workspace_name == ""
        ])
    for target in ctx.attr.torch_free:
        graph["test_tags"][str(target.label)] = target[TagsInfo].tags
    ctx.actions.write(out, json.encode_indent(graph, indent = " "))
    return [DefaultInfo(files = depset([out]), runfiles = ctx.runfiles(files = [out]))]

golden_action_graph = rule(
    implementation = _golden_action_graph_impl,
    doc = "Writes <name>.json: each target's actions' main-repository inputs and tags, " +
          "and each Python target's import paths.",
    attrs = {
        "targets": attr.label_list(aspects = [_inputs_aspect]),
        "tools": attr.label_list(providers = [PyInfo], doc = "The golden actions' tool."),
        "torch_free": attr.label_list(
            providers = [PyInfo],
            aspects = [_tags_aspect],
            doc = "Kernel tests, which must not carry PyTorch.",
        ),
    },
)
