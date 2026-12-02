#!/usr/bin/env python3
"""Tests of scripts/check-job-timeouts.py (Issue #1843).

Usage: python3 scripts/test_check_job_timeouts.py
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check-job-timeouts.py"
_spec = importlib.util.spec_from_file_location("check_job_timeouts", SCRIPT)
cjt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cjt)

WORKFLOW = """\
name: Example

on:
  pull_request:

env:
  # a top-level key after `on:`, before `jobs:`
  FOO: bar

jobs:
  # ==========
  # A job with a matrix
  # ==========
  test:
    name: Test (${{ matrix.os }})
    strategy:
      matrix:
        os: [ubuntu-latest]
    runs-on: ${{ matrix.os }}
    timeout-minutes: 30  # twice the longest run
    steps:
      - name: Run
        run: |
          echo "runs-on: deeper lines are not the job's keys"
          timeout-minutes: 0

  interop:
    needs: [test]
    uses: ./.github/workflows/other.yml

  gate:
    needs:
      [
        test,
        interop,
      ]
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - run: echo done
"""


def line_of(text: str, line: str) -> int:
    """The number, from 1, of the one line of `text` that is `line`."""
    lines = text.split("\n")
    assert lines.count(line) == 1, line
    return lines.index(line) + 1


TEST, INTEROP, GATE = (line_of(WORKFLOW, f"  {job}:") for job in ("test", "interop", "gate"))


def problems(text: str) -> list[str]:
    return cjt.check("example.yml", cjt.jobs_of(text))


class JobsOfTest(unittest.TestCase):
    def test_reads_each_job_and_its_own_keys(self):
        jobs = cjt.jobs_of(WORKFLOW)
        self.assertEqual([job.id for job in jobs], ["test", "interop", "gate"])
        test, interop, gate = jobs
        self.assertEqual(test.keys["runs-on"], "${{ matrix.os }}")
        self.assertEqual(test.keys["timeout-minutes"], "30  # twice the longest run")
        self.assertEqual(interop.keys["uses"], "./.github/workflows/other.yml")
        self.assertNotIn("timeout-minutes", interop.keys)
        self.assertEqual(gate.keys["timeout-minutes"], "10")

    def test_numbers_each_job_by_its_line(self):
        test = cjt.jobs_of(WORKFLOW)[0]
        self.assertEqual(WORKFLOW.split("\n")[test.line - 1], "  test:")

    def test_ends_at_the_next_top_level_key(self):
        jobs = cjt.jobs_of("jobs:\n  a:\n    runs-on: x\nafter:\n  b:\n    runs-on: y\n")
        self.assertEqual([job.id for job in jobs], ["a"])

    def test_requires_exactly_one_top_level_jobs(self):
        with self.assertRaisesRegex(cjt.WorkflowError, "found 0"):
            cjt.jobs_of("on:\n  push:\n")
        with self.assertRaisesRegex(cjt.WorkflowError, "found 0"):
            cjt.jobs_of("x:\n  jobs:\n    a:\n")
        with self.assertRaisesRegex(cjt.WorkflowError, "found 2"):
            cjt.jobs_of("jobs:\n  a:\n    runs-on: x\njobs:\n  b:\n    runs-on: y\n")

    def test_fails_on_a_line_it_cannot_read(self):
        for text, message in [
            ("jobs:\n  a: {runs-on: x}\n", "expected a job's key"),
            ("jobs:\n  - a\n", "expected a job's key"),
            ("jobs:\n    runs-on: x\n", "a key before the first job"),
            ("jobs:\n  a:\n    - runs-on: x\n", "expected a key of job `a`"),
            ("jobs:\n  a:\n   runs-on: x\n", "unsupported indent"),
            ("jobs:\n a:\n", "unsupported indent"),
        ]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(cjt.WorkflowError, message):
                    cjt.jobs_of(text)


class CheckTest(unittest.TestCase):
    def test_jobs_with_a_limit_and_a_caller_without_one_pass(self):
        self.assertEqual(problems(WORKFLOW), [])

    def test_a_job_on_a_runner_without_a_limit_is_named(self):
        text = WORKFLOW.replace("    timeout-minutes: 10\n", "")
        self.assertEqual(
            problems(text),
            [f"example.yml:{GATE}: job `gate` runs on a runner but sets no `timeout-minutes`"],
        )

    def test_a_limit_must_be_a_whole_number_above_0(self):
        for value in ["0", "-5", "1.5", "${{ matrix.limit }}", "'30'", "030"]:
            with self.subTest(value=value):
                text = WORKFLOW.replace("timeout-minutes: 10\n", f"timeout-minutes: {value}\n")
                self.assertEqual(
                    problems(text),
                    [
                        f"example.yml:{GATE}: job `gate` sets `timeout-minutes: {value}`,"
                        " not a whole number above 0"
                    ],
                )

    def test_an_empty_limit_is_not_a_number(self):
        text = WORKFLOW.replace("timeout-minutes: 10\n", "timeout-minutes:\n")
        self.assertEqual(
            problems(text),
            [f"example.yml:{GATE}: job `gate` sets `timeout-minutes: `, not a whole number above 0"],
        )

    def test_a_caller_of_a_reusable_workflow_cannot_set_a_limit(self):
        text = WORKFLOW.replace(
            "    uses: ./.github/workflows/other.yml\n",
            "    uses: ./.github/workflows/other.yml\n    timeout-minutes: 30\n",
        )
        self.assertEqual(
            problems(text),
            [
                f"example.yml:{INTEROP}: job `interop` calls a reusable workflow,"
                " which cannot set `timeout-minutes`"
            ],
        )

    def test_a_job_needs_exactly_one_of_runs_on_and_uses(self):
        neither = "jobs:\n  a:\n    steps:\n      - run: x\n"
        self.assertEqual(
            cjt.check("x.yml", cjt.jobs_of(neither)),
            ["x.yml:2: job `a` has neither `runs-on` and `uses`"],
        )
        both = "jobs:\n  a:\n    runs-on: x\n    uses: ./y.yml\n"
        self.assertEqual(
            cjt.check("x.yml", cjt.jobs_of(both)),
            ["x.yml:2: job `a` has both `runs-on` and `uses`"],
        )


class MainTest(unittest.TestCase):
    """The script as CI runs it, on a directory of workflows."""

    def run_script(self, files: dict[str, str]) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in files.items():
                (Path(tmp) / name).write_text(text, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(SCRIPT), "--workflows", tmp],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_passes_with_exit_code_0(self):
        result = self.run_script({"a.yml": WORKFLOW, "b.yml": WORKFLOW})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK: 4 jobs in 2 workflows set `timeout-minutes` (2 call", result.stdout)

    def test_fails_with_exit_code_1_naming_every_problem(self):
        result = self.run_script(
            {
                "a.yml": WORKFLOW.replace("    timeout-minutes: 30  # twice the longest run\n", ""),
                "b.yml": "on:\n  push:\n",
            }
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"a.yml:{TEST}: job `test` runs on a runner but sets no `timeout-minutes`", result.stderr)
        self.assertIn("b.yml: expected one top-level `jobs:`, found 0", result.stderr)
        self.assertIn("2 problems in the time limits of", result.stderr)

    def test_fails_on_a_directory_without_workflows(self):
        result = self.run_script({})
        self.assertEqual(result.returncode, 1)
        self.assertIn("no workflow files", result.stderr)

    def test_the_repository_workflows_pass(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT)], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
