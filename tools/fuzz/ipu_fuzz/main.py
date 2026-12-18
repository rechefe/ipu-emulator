"""Command line of the differential fuzzer (``bazel run //tools/fuzz:fuzz``).

    bazel run //tools/fuzz:fuzz -- --seed 7 --cycles 200000   # a campaign
    bazel run //tools/fuzz:fuzz -- --replay tools/fuzz/corpus/*.json

A campaign's failing case is shrunk, printed and saved into ``tools/fuzz/corpus``
of the workspace (``--save-dir`` to change it). Exit status 1 on a mismatch.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from ipu_fuzz.campaign import Budget, Campaign, failure_dir, failure_message
from ipu_fuzz.case import load_case
from ipu_fuzz.pool import build_pool


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fuzz", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="the campaign's seed (default 0)")
    parser.add_argument("--cycles", type=int, default=None, help="stop after this many cycles")
    parser.add_argument("--cases", type=int, default=None, help="stop after this many cases")
    parser.add_argument("--save-dir", type=Path, default=None, help="where a failing case goes")
    parser.add_argument("--replay", type=Path, nargs="+", default=None, help="case files to run")
    return parser


def _workspace_path(path: Path) -> Path:
    root = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    return path if path.is_absolute() or not root else Path(root) / path


def _replay(campaign: Campaign, paths: Sequence[Path]) -> int:
    failed = 0
    for path in paths:
        result = campaign.compare(load_case(_workspace_path(path).read_text(encoding="utf-8")))
        verdict = "ok" if result.divergence is None else str(result.divergence)
        print(f"{path}: {result.cycles} cycles: {verdict}")
        failed += result.divergence is not None
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run a campaign or replay case files; 1 on a mismatch."""
    args = _parser().parse_args(argv)
    campaign = Campaign(build_pool())
    if args.replay:
        return _replay(campaign, args.replay)
    budget = Budget(args.cycles, args.cases if args.cases or args.cycles else 100)
    report = campaign.run(args.seed, budget)
    print(report.summary())
    if report.failure is None:
        return 0
    directory = failure_dir() if args.save_dir is None else _workspace_path(args.save_dir)
    print(failure_message(report.failure, report.failure.save(directory)))
    return 1


if __name__ == "__main__":
    sys.exit(main())
