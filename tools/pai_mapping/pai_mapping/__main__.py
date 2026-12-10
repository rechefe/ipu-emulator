"""``python -m pai_mapping <id> [--variant v]`` prints a model's per-layer table and totals.

``python -m pai_mapping --all`` prints one summary row a model; ``--list`` the ids.
"""

from __future__ import annotations

import argparse

from pai_mapping.core import CLOCK_HZ, markdown, summary
from pai_mapping.registry import MODELS, build, variants


def summary_rows() -> list[str]:
    """One markdown row a model (default variant): cycles, runs/s, utilization, docs figure."""
    rows = [
        "| Model | Cycles | M | Runs/s at 1 GHz | Utilization | Docs M |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for model_id, module in MODELS.items():
        model = build(model_id)
        cycles = model.cycles()
        rows.append(
            f"| {model_id} | {cycles:,} | {cycles / 1e6:,.2f} | {CLOCK_HZ / cycles:.2f} "
            f"| {100 * model.utilization():.1f}% | {module.DOCS_M} |"
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pai_mapping", description=__doc__)
    parser.add_argument("model", nargs="?", choices=sorted(MODELS), help="model id")
    parser.add_argument("--variant", help="a named variant of the model")
    parser.add_argument("--all", action="store_true", help="one summary row a model")
    parser.add_argument("--list", action="store_true", help="list the ids and their variants")
    args = parser.parse_args(argv)
    if args.list:
        for model_id in sorted(MODELS):
            print(model_id, " ".join(variants(model_id)))
    elif args.all:
        print("\n".join(summary_rows()))
    elif args.model:
        model = build(args.model, args.variant)
        print(f"# {model.title}\n\n{markdown(model)}\n\n{summary(model)}")
    else:
        parser.error("give a model id, --all or --list")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
