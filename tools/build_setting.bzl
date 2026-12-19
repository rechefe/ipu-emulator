"""bool_setting: a Boolean build setting that only a transition sets (#353).

A Starlark transition cannot set --define, so a build mode that a target must
force on (//tools/bench:backend_report builds with prototyping on) is also a
build setting. `flag = False`: the command line keeps its --define.
"""

BoolSettingInfo = provider(doc = "A bool_setting's value.", fields = ["value"])

def _bool_setting_impl(ctx):
    return [BoolSettingInfo(value = ctx.build_setting_value)]

bool_setting = rule(
    implementation = _bool_setting_impl,
    build_setting = config.bool(flag = False),
)
