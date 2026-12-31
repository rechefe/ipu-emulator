"""One query schema per op (``kernels/query_schemas.toml``).

A routing query ``(op, params)`` reaches a kernel only when every name in it is
a parameter of that kernel (``check_params`` refuses an unknown one). Two
families that computed the same op under different names for the same thing
(``in_channels`` and ``cin``) therefore never met: a compiler's query was
accepted by one family and refused by the other. The schema is the op's one
vocabulary, declared once; :func:`violations` holds every kernel of the op to
it, and :meth:`ipu_harness.registry.Registry.load` keeps a kernel that breaks
it out of routing, with the reason, in ``Registry.invalid``.

A kernel of a scheduled op:

* declares every schema parameter, under the schema's type (a kernel that
  restricts one gives it ``choices``), so a query in the vocabulary is never
  refused as "no parameter";
* may add parameters of its own, but not as ``query_required``: a query cannot
  be asked for a name outside the vocabulary;
* uses none of the schema's retired names (its ``aliases``) for anything.

Ops without a schema are not checked.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ipu_emu.errors import ConfigurationError
from ipu_harness.manifest import KernelManifest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

__all__ = ["SCHEMAS_NAME", "OpSchema", "load_schemas", "violations"]

#: The file, beside the families, that declares the schemas.
SCHEMAS_NAME = "query_schemas.toml"

_TYPES = ("int", "float", "bool", "str")


@dataclass(frozen=True)
class OpSchema:
    """The vocabulary of one op's queries.

    Attributes:
        op: The op.
        params: Each query parameter's name and type.
        aliases: Retired names, each with what replaces it.
    """

    op: str
    params: Mapping[str, str]
    aliases: Mapping[str, str]


def load_schemas(root: Path) -> Mapping[str, OpSchema]:
    """The schemas declared in ``<root>/query_schemas.toml`` (none without it).

    Raises:
        ConfigurationError: The file does not read, or an op's table is not
            ``params`` (name to type) and ``aliases`` (name to a note).
    """
    path = root / SCHEMAS_NAME
    if not path.is_file():
        return MappingProxyType({})
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ConfigurationError(f"{path}: {error}") from error
    schemas: dict[str, OpSchema] = {}
    for op, table in data.items():
        params, aliases = table.get("params"), table.get("aliases", {})
        extra = set(table) - {"params", "aliases"}
        if not isinstance(params, dict) or not params or extra:
            raise ConfigurationError(f"{path}: [{op}] is params (name = type) and aliases only")
        if bad := {n: t for n, t in params.items() if t not in _TYPES}:
            raise ConfigurationError(f"{path}: [{op}] params {bad} are not one of {_TYPES}")
        if both := sorted(set(aliases) & set(params)):
            raise ConfigurationError(f"{path}: [{op}] {both} are both parameters and aliases")
        schemas[op] = OpSchema(op, MappingProxyType(params), MappingProxyType(dict(aliases)))
    return MappingProxyType(schemas)


def violations(manifest: KernelManifest, schemas: Mapping[str, OpSchema]) -> list[str]:
    """Where ``manifest`` leaves its op's schema; empty when it keeps it.

    Args:
        manifest: The kernel (or template).
        schemas: :func:`load_schemas`'s.

    Returns:
        One sentence per problem, each naming the parameter.
    """
    schema = schemas.get(manifest.op)
    if schema is None:
        return []
    problems = []
    for name, decl in manifest.params.items():
        if name in schema.aliases:
            problems.append(f"{name}: the {manifest.op} schema calls this {schema.aliases[name]}")
        elif name in schema.params:
            if decl.type != schema.params[name]:
                problems.append(
                    f"{name} is {decl.type}, the {manifest.op} schema's is {schema.params[name]}"
                )
        elif decl.query_required:
            problems.append(f"{name} is query_required but no part of the {manifest.op} schema")
    for name in schema.params:
        if name not in manifest.params:
            problems.append(f"{name} is not declared (the {manifest.op} schema's parameter)")
    return problems
