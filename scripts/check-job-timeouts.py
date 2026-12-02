#!/usr/bin/env python3
"""Check that every job of the workflows sets a time limit.

A job without `timeout-minutes` runs until GitHub's default of 360 minutes
when it hangs, and its log cannot be read until it ends: on 2026-12-02 a
deadlocked test (Issue #1842) held a Windows runner of Regression for hours
(Issue #1843). Each job's limit is about twice its longest successful run;
the comment above `jobs:` in each workflow gives the rule.

This script reads every workflow in `.github/workflows/` and fails when a
job that runs on a runner (`runs-on:`) has no `timeout-minutes:` whose value
is a whole number above 0, written as a number rather than an expression so
that this script can read it. A job that calls a reusable workflow (`uses:`)
cannot set one and is skipped; the jobs of the called workflow are checked
in their own file.

The workflows are read without a YAML library, as
`scripts/check-ci-filters.py` reads its filters, and only in the form they
use: the top-level `jobs:` key, each job as a key two spaces deep under it,
and the job's own keys four spaces deep. Deeper lines, blank lines and
comments are skipped. A workflow without a top-level `jobs:`, a line two
spaces deep that is not a job's key, or a job with neither `runs-on:` nor
`uses:` fails the check rather than being misread.

Usage:
  python3 scripts/check-job-timeouts.py
  python3 scripts/check-job-timeouts.py --workflows <dir>

`--workflows` reads the `*.yml` files of another directory (by default
`.github/workflows`). Exit code 0 when every job has a limit, 1 otherwise.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

WORKFLOWS = Path(".github/workflows")

JOB = re.compile(r"  (?P<id>[A-Za-z0-9_-]+):\s*(?:#.*)?")
JOB_KEY = re.compile(r"    (?P<key>[A-Za-z0-9_-]+):(?:\s+(?P<value>.*?))?\s*")
LIMIT = re.compile(r"[1-9][0-9]*")


class WorkflowError(Exception):
    """A workflow this script cannot read."""


class Job:
    """A job's own keys and their values as written, and the line it starts on."""

    def __init__(self, id: str, line: int) -> None:
        self.id = id
        self.line = line
        self.keys: dict[str, str] = {}


def jobs_of(text: str) -> list[Job]:
    """The jobs of the one top-level `jobs:` in `text`, in order."""
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if re.fullmatch(r"jobs:\s*(?:#.*)?", line)]
    if len(starts) != 1:
        raise WorkflowError(f"expected one top-level `jobs:`, found {len(starts)}")
    jobs: list[Job] = []
    for number, line in enumerate(lines[starts[0] + 1 :], starts[0] + 2):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            break
        if indent == 2:
            job = JOB.fullmatch(line.rstrip())
            if job is None:
                raise WorkflowError(f"line {number}: expected a job's key: {stripped}")
            jobs.append(Job(job["id"], number))
        elif indent == 4:
            key = JOB_KEY.fullmatch(line.rstrip())
            if not jobs:
                raise WorkflowError(f"line {number}: a key before the first job: {stripped}")
            if key is None:
                raise WorkflowError(f"line {number}: expected a key of job `{jobs[-1].id}`: {stripped}")
            jobs[-1].keys[key["key"]] = key["value"] or ""
        elif indent < 4:
            raise WorkflowError(f"line {number}: unsupported indent under `jobs:`: {stripped}")
    return jobs


def check(name: str, jobs: list[Job]) -> list[str]:
    """The problems of the jobs of workflow `name`, one line each."""
    problems = []
    for job in jobs:
        where = f"{name}:{job.line}: job `{job.id}`"
        runner = "runs-on" in job.keys
        caller = "uses" in job.keys
        limit = job.keys.get("timeout-minutes")
        if runner == caller:
            problems.append(f"{where} has {'both' if runner else 'neither'} `runs-on` and `uses`")
        elif caller:
            if limit is not None:
                problems.append(f"{where} calls a reusable workflow, which cannot set `timeout-minutes`")
        elif limit is None:
            problems.append(f"{where} runs on a runner but sets no `timeout-minutes`")
        elif not LIMIT.fullmatch(limit.split("#")[0].strip()):
            problems.append(f"{where} sets `timeout-minutes: {limit}`, not a whole number above 0")
    return problems


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workflows", type=Path, default=root / WORKFLOWS)
    args = parser.parse_args()

    files = sorted(args.workflows.glob("*.yml"))
    if not files:
        print(f"{args.workflows}: no workflow files", file=sys.stderr)
        return 1
    problems = []
    limited = calling = 0
    for path in files:
        try:
            jobs = jobs_of(path.read_text(encoding="utf-8"))
        except WorkflowError as error:
            problems.append(f"{path.name}: {error}")
            continue
        problems += check(path.name, jobs)
        limited += sum("runs-on" in job.keys for job in jobs)
        calling += sum("uses" in job.keys for job in jobs)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"{len(problems)} problems in the time limits of {args.workflows}", file=sys.stderr)
        return 1
    print(
        f"OK: {limited} jobs in {len(files)} workflows set `timeout-minutes`"
        f" ({calling} call a reusable workflow)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
