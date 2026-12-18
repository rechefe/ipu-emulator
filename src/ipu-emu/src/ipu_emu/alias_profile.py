"""Extensible, opt-in ISA measurements. No detector changes architectural stats.

Detectors consume completed execution events and return evidence-backed matches.
Register a factory on a registry copy to add an alias without editing the runner.
An observation is a measured motif, not a claim that its cycles can be removed.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ipu_emu.errors import ConfigurationError


@dataclass(frozen=True)
class AliasDefinition:
    id: str
    name: str
    unit: str = "occurrences"
    description: str = ""
    modes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Event:
    id: int
    cycle: int
    pc: int
    slot: str
    instruction: str
    facts: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Match:
    alias: str
    events: tuple[Event, ...]
    subtype: str = "default"
    status: str = "verified"
    metrics: dict[str, int] = field(default_factory=dict)
    reason: str = ""


class Detector(Protocol):
    def observe(self, event: Event) -> Iterable[Match]: ...


class DetectorRegistry:
    def __init__(self):
        self.entries: dict[str, tuple[AliasDefinition, Callable[[], Detector]]] = {}

    def register(self, definition: AliasDefinition, factory: Callable[[], Detector]):
        if not definition.id or definition.id in self.entries:
            raise ConfigurationError(f"duplicate or empty alias id: {definition.id!r}")
        if not callable(factory):
            raise TypeError("detector factory must be callable")
        self.entries[definition.id] = (definition, factory)
        return self

    def copy(self):
        result = DetectorRegistry()
        result.entries.update(self.entries)
        return result


class AliasProfile:
    """Per-state profiler; independent detector instances, bounded example storage.

    Membership uses an integer bitset per event, not full event retention. This
    preserves exact overlap and union counts even for sequences completed later.
    Event membership is linear in executed instructions; examples are bounded.

    ``ipu_emu.reference`` re-exports it (API 2.3.0) as a plain-data result:
    a tool makes one with ``AliasProfile(metadata=...)``, attaches it with
    ``ReferenceModel.attach_alias_profile``, and reads the report the model
    fills with :meth:`to_dict`, :meth:`to_json` and :meth:`format_summary`.
    A backend that measures the aliases itself fills an attached profile
    with :meth:`fill`; this emulator records into it as it runs, through
    members that are internal (:meth:`with_registry`, :meth:`bind`,
    ``observer``, :meth:`emit`, :meth:`record`, ...).

    Args:
        metadata: Names the run in the report (``kernel``, ``case``); the
            model adds ``mode`` and ``dtype``.
    """

    def __init__(self, *, metadata: Mapping[str, str] | None = None) -> None:
        self._configure(None, examples=3, metadata=metadata)

    @classmethod
    def with_registry(
        cls,
        registry: DetectorRegistry | None,
        *,
        examples: int = 3,
        metadata: Mapping[str, str] | None = None,
    ) -> AliasProfile:
        """A profile that runs *registry*'s detectors (the default registry's
        when ``None``) and keeps *examples* examples per measurement.
        Emulator-only: not part of the reference API."""
        profile = cls.__new__(cls)
        profile._configure(registry, examples=examples, metadata=metadata)
        return profile

    def _configure(
        self,
        registry: DetectorRegistry | None,
        *,
        examples: int,
        metadata: Mapping[str, str] | None,
    ) -> None:
        if registry is None:
            from ipu_emu.alias_detectors import default_registry

            registry = default_registry()
        if examples < 0:
            raise ConfigurationError("examples must be nonnegative")
        self.registry = registry.copy()
        self.detectors = [(key, factory()) for key, (_, factory) in self.registry.entries.items()]
        self.listeners = {}
        for owner, detector in self.detectors:
            for slot in getattr(detector, "slots", ("*",)):
                self.listeners.setdefault(slot, []).append((owner, detector))
        self.example_limit = examples
        self.metadata = dict(metadata or {})
        self.results: dict[tuple[str, str, str], dict] = {}
        self.membership: dict[int, int] = {}
        self.cycle_membership: dict[int, int] = {}
        self.bits = {key: 1 << i for i, key in enumerate(self.registry.entries)}
        self.cycles = 0
        self.events = 0
        self.read_bytes = 0
        self.write_bytes = 0
        self.read_regions = set()
        self._bridge = None
        # The report fill() gave, which to_dict() returns; None while the
        # emulator records into the profile instead.
        self._filled: dict[str, Any] | None = None

    @property
    def observer(self):
        """The ``ExecutionObserver`` recording a state for this profile, or ``None``."""
        return self._bridge

    def bind(self, state):
        """The observer that records *state* for this profile, made on first use.

        Raises:
            ConfigurationError: The profile already records another state.
        """
        if self._filled is not None:
            raise ConfigurationError("a filled AliasProfile is a result: attach a new one")
        if self._bridge is None:
            from ipu_emu.alias_observer import ExecutionObserver

            self._bridge = ExecutionObserver(self, state)
        elif self._bridge.state is not state:
            raise ConfigurationError("an AliasProfile belongs to a single IpuState")
        return self._bridge

    def bind_backend(self, bridge) -> None:
        """Hand the profile to a backend that measures the aliases itself
        (internal): *bridge* stands in for the observer, so :meth:`fill`
        refuses other callers and another model refuses the profile.

        Raises:
            ConfigurationError: The profile is filled or already bound.
        """
        if self._filled is not None:
            raise ConfigurationError("a filled AliasProfile is a result: attach a new one")
        if self._bridge is not None:
            raise ConfigurationError("an AliasProfile belongs to a single model")
        self._bridge = bridge

    def fill_as(self, bridge, report: Mapping[str, Any]) -> None:
        """:meth:`fill` by the backend that :meth:`bind_backend` bound with
        *bridge* (internal); the profile stays bound.

        Raises:
            ConfigurationError: *bridge* is not the bound one, or *report*
                is not a schema-1 report.
        """
        if self._bridge is not bridge:
            raise ConfigurationError("only the model this AliasProfile is attached to fills it")
        self._bridge = None
        try:
            self.fill(report)
        finally:
            self._bridge = bridge

    def detach(self) -> None:
        """Stop recording: the observer stops watching its state, and the
        profile is free to :meth:`bind` another."""
        if self._bridge is not None:
            self._bridge.detach()
            self._bridge = None

    def emit(self, event: Event):
        self.events += 1
        self.read_bytes += event.facts.get("read_bytes", 0)
        self.write_bytes += event.facts.get("write_bytes", 0)
        self.read_regions.update(
            (address, size)
            for kind, address, size in event.facts.get("accesses", ())
            if kind == "read"
        )
        self.observe(event)

    def observe(self, event):
        for owner, detector in (*self.listeners.get(event.slot, ()), *self.listeners.get("*", ())):
            for match in detector.observe(event):
                if match.alias != owner:
                    raise ValueError(f"detector {owner} emitted another alias: {match.alias}")
                self.record(match)

    def record(self, match: Match):
        if match.alias not in self.bits or not match.events:
            raise ValueError("match needs a registered alias and execution evidence")
        if match.status not in ("verified", "candidate"):
            raise ValueError(f"invalid match status: {match.status}")
        key = (match.alias, match.subtype, match.status)
        row = self.results.setdefault(
            key, dict(count=0, metrics=Counter(), sites=Counter(), examples=[])
        )
        evidence = {
            e.id: e
            for original in match.events
            for e in (original.facts.get("events", ()) if original.slot == "cycle" else (original,))
        }
        cycles = {e.cycle for e in (*match.events, *evidence.values())}
        row["count"] += 1
        row["sites"][str(match.events[-1].pc)] += 1
        row["metrics"].update(match.metrics)
        row["metrics"].update(
            {
                "participating_instructions": len(evidence),
                "participating_cycles": len(cycles),
                "elapsed_cycles": max(cycles) - min(cycles) + 1,
                "read_bytes": sum(e.facts.get("read_bytes", 0) for e in evidence.values()),
                "write_bytes": sum(e.facts.get("write_bytes", 0) for e in evidence.values()),
                "active_lanes": sum(e.facts.get("active_lanes", 0) for e in evidence.values()),
            }
        )
        if match.status == "verified":
            bit = self.bits[match.alias]
            for e in evidence.values():
                self.membership[e.id] = self.membership.get(e.id, 0) | bit
            for cycle in cycles:
                self.cycle_membership[cycle] = self.cycle_membership.get(cycle, 0) | bit
        if len(row["examples"]) < self.example_limit:
            row["examples"].append(
                {
                    "reason": match.reason,
                    "events": [
                        {
                            "id": e.id,
                            "cycle": e.cycle,
                            "pc": e.pc,
                            "slot": e.slot,
                            "instruction": e.instruction,
                        }
                        for e in evidence.values()
                    ],
                }
            )

    @property
    def filled(self) -> bool:
        """Whether :meth:`fill` gave the report (internal)."""
        return self._filled is not None

    def fill(self, report: Mapping[str, Any]) -> None:
        """Replace the profile's report with *report* (2.3.0): how a backend
        that measures the aliases itself fills an attached profile, after
        each ``step``, ``run`` or ``debug_run``. :meth:`to_dict` then returns
        a copy of it, and :meth:`to_json` and :meth:`format_summary` read it.

        Args:
            report: A report in :meth:`to_dict`'s schema (``schema_version``
                1); it is copied.

        Raises:
            ConfigurationError: *report* is not a schema-1 report, or this
                emulator records into the profile.
        """
        if self._bridge is not None:
            raise ConfigurationError("this emulator records into this AliasProfile as it runs")
        if not isinstance(report, Mapping) or report.get("schema_version") != 1:
            raise ConfigurationError("an alias report has schema_version 1")
        self._filled = copy.deepcopy(dict(report))

    def to_dict(self) -> dict[str, Any]:
        """The profile as a report: its metadata, its totals, each alias's
        measurements and the instruction groups several aliases share.

        The report (``schema_version`` 1) holds ``metadata`` (the caller's,
        with the model's ``mode`` and ``dtype``); ``totals`` (``cycles``,
        ``instructions``, ``read_bytes``, ``write_bytes``,
        ``unique_read_bytes``, ``unique_profiled_instructions``,
        ``unique_profiled_cycles``); ``aliases``, by alias ID, each with its
        ``name``, ``unit``, ``description``, ``supported_modes``, ``status``
        and ``measurements``; and ``overlap_instruction_groups``.
        """
        if self._filled is not None:
            return copy.deepcopy(self._filled)
        aliases = {}
        for key, (definition, _) in self.registry.entries.items():
            rows = [
                {
                    "subtype": subtype,
                    "status": status,
                    "count": row["count"],
                    "metrics": dict(row["metrics"]),
                    "sites": dict(row["sites"]),
                    "examples": row["examples"],
                }
                for (alias, subtype, status), row in self.results.items()
                if alias == key
            ]
            aliases[key] = {
                "name": definition.name,
                "unit": definition.unit,
                "description": definition.description,
                "supported_modes": list(definition.modes),
                "status": (
                    "unsupported_mode"
                    if definition.modes and self.metadata.get("mode") not in definition.modes
                    else "observed"
                    if rows
                    else "no_observed_match"
                ),
                "measurements": rows,
            }
        overlaps = Counter(self.membership.values())
        unique_read_bytes, end = 0, 0
        for address, size in sorted(self.read_regions):
            unique_read_bytes += max(0, address + size - max(address, end))
            end = max(end, address + size)
        return {
            "schema_version": 1,
            "metadata": self.metadata,
            "totals": {
                "cycles": self.cycles,
                "instructions": self.events,
                "read_bytes": self.read_bytes,
                "write_bytes": self.write_bytes,
                "unique_read_bytes": unique_read_bytes,
                "unique_profiled_instructions": len(self.membership),
                "unique_profiled_cycles": len(self.cycle_membership),
            },
            "aliases": aliases,
            "overlap_instruction_groups": [
                {
                    "aliases": [key for key, bit in self.bits.items() if mask & bit],
                    "instructions": count,
                }
                for mask, count in sorted(overlaps.items())
            ],
        }

    def to_json(self, **kwargs: Any) -> str:
        """:meth:`to_dict` as JSON; *kwargs* go to ``json.dumps``."""
        return json.dumps(self.to_dict(), **kwargs)

    def format_summary(self) -> str:
        """One line per alias measurement, as ``--profile-aliases`` prints it."""
        lines = ["--- Full ISA measurements (overlapping; no savings estimates) ---"]
        for key, entry in self.to_dict()["aliases"].items():
            if not entry["measurements"]:
                lines.append(f"{key}: {entry['status'].replace('_', ' ')}")
            for row in entry["measurements"]:
                lines.append(
                    f"{key}/{row['subtype']}: {row['count']} {entry['unit']} "
                    f"({row['status']}), {row['metrics']['participating_cycles']} participating cycles"
                )
        return "\n".join(lines)
