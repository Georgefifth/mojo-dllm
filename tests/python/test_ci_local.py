from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_STEP_IDS = [
    "hygiene",
    "format",
    "build",
    "build-id",
    "tests",
    "no-gpu",
    "visual",
    "env",
    "gpu-test-count",
    "gpu-tests",
    "gpu-build",
    "shellcheck",
    "yamllint",
    "markdownlint",
    "launcher-tests",
    "script-lock",
    "extra-tests",
    "ec2-selftest",
    "claims",
    "python-tool-tests",
    "fixtures",
    "docs",
    "action-pins",
    "versions",
]


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script_text = (ROOT / "scripts" / "ci-local.sh").read_text(encoding="utf-8")
    (scripts / "ci-local.sh").write_text(script_text, encoding="utf-8", newline="\n")
    for name, contents in {
        "check_hygiene.sh": "exit 0\n",
        "check_format.sh": "exit 0\n",
        "build.sh": "exit 1\n",
    }.items():
        (scripts / name).write_text(contents, encoding="utf-8")
    return tmp_path


def run_ci_local(
    fake_root: Path, *args: str, extra_path: Path | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["MOJO"] = "/bin/false"
    if extra_path is not None:
        env["PATH"] = os.pathsep.join((str(extra_path), env.get("PATH", "")))
    return subprocess.run(
        ["bash", str(fake_root / "scripts" / "ci-local.sh"), *args],
        cwd=fake_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_list_prints_every_step_id_without_running_steps(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--list")

    assert result.returncode == 0
    assert result.stdout.splitlines() == EXPECTED_STEP_IDS
    assert "==>" not in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--bogus",),
        ("--fast", "--bogus"),
        ("--bogus", "--list"),
    ],
)
def test_unknown_flag_in_any_position_fails_before_running_steps(
    fake_root: Path, args: tuple[str, ...]
) -> None:
    result = run_ci_local(fake_root, *args)

    assert result.returncode == 2
    assert result.stderr == "ci-local: unknown flag --bogus\n"
    assert "==>" not in result.stdout


def test_list_exits_before_later_arguments(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--list", "--bogus")

    assert result.returncode == 0
    assert result.stdout.splitlines() == EXPECTED_STEP_IDS


def test_fast_mode_still_runs_the_gates(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--fast")

    assert result.returncode == 1
    assert "==> hygiene" in result.stdout
    assert "==> mojo format" in result.stdout
    assert "==> build -Werror" in result.stdout
    assert "==> summary (fast)" in result.stdout


def test_help_shows_every_option_and_the_full_header(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--help")

    assert result.returncode == 0
    assert "--list" in result.stdout
    assert result.stdout.splitlines()[-1] == (
        "# did not run and a gate that passed must not look the same."
    )


def test_step_calls_match_the_listed_ids(fake_root: Path) -> None:
    script = (ROOT / "scripts" / "ci-local.sh").read_text(encoding="utf-8")
    called_ids = re.findall(r"^\s*step ([a-z0-9-]+) ", script, re.MULTILINE)

    result = run_ci_local(fake_root, "--list")

    assert result.returncode == 0
    assert len(called_ids) == len(EXPECTED_STEP_IDS)
    assert set(called_ids) == set(EXPECTED_STEP_IDS)
    assert result.stdout.splitlines() == EXPECTED_STEP_IDS


def test_only_rejects_unknown_ids_before_running_steps(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--only", "nope")

    assert result.returncode == 2
    assert result.stderr == (
        "ci-local: unknown step id 'nope'. Run scripts/ci-local.sh --list for the ids.\n"
    )
    assert "==>" not in result.stdout


def test_only_rejects_a_trailing_empty_step_id(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--only", "build,")

    assert result.returncode == 2
    assert result.stderr == (
        "ci-local: unknown step id ''. Run scripts/ci-local.sh --list for the ids.\n"
    )
    assert "==>" not in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--only", "build", "--fast"),
        ("--fast", "--only", "build"),
    ],
)
def test_only_cannot_be_combined_with_fast(
    fake_root: Path, args: tuple[str, ...]
) -> None:
    result = run_ci_local(fake_root, *args)

    assert result.returncode == 2
    assert result.stderr == "ci-local: --only cannot be combined with --fast\n"
    assert "==>" not in result.stdout


@pytest.mark.parametrize("args", [("--only",), ("--only", "")])
def test_only_requires_a_nonempty_list(fake_root: Path, args: tuple[str, ...]) -> None:
    result = run_ci_local(fake_root, *args)

    assert result.returncode == 2
    assert (
        result.stderr == "ci-local: --only needs a comma-separated list of step ids\n"
    )
    assert "==>" not in result.stdout


def test_repeated_only_requires_its_own_argument(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--only", "hygiene", "--only")

    assert result.returncode == 2
    assert (
        result.stderr == "ci-local: --only needs a comma-separated list of step ids\n"
    )
    assert "==>" not in result.stdout


@pytest.mark.parametrize("previous_id", ["nope", ""])
def test_only_rejects_repeated_selectors_without_overriding_prior_values(
    fake_root: Path, previous_id: str
) -> None:
    result = run_ci_local(fake_root, "--only", previous_id, "--only", "hygiene")

    assert result.returncode == 2
    assert result.stderr == "ci-local: --only may be specified only once\n"
    assert "==>" not in result.stdout


@pytest.mark.parametrize("line_break", ["\n", "\r", "\r\n"])
def test_only_rejects_line_breaks_inside_the_id_list(
    fake_root: Path, line_break: str
) -> None:
    result = run_ci_local(fake_root, "--only", f"hygiene{line_break}unknown")

    assert result.returncode == 2
    assert result.stderr == "ci-local: --only step ids cannot contain line breaks\n"
    assert "==>" not in result.stdout


def test_only_runs_a_passing_step_and_marks_both_partial_summaries(
    fake_root: Path,
) -> None:
    result = run_ci_local(fake_root, "--only", "hygiene")

    assert result.returncode == 0
    assert "==> summary (partial run: hygiene)" in result.stdout
    assert "  PASS  hygiene (secrets, employer name)" in result.stdout
    assert "==> mojo format" not in result.stdout
    assert result.stdout.splitlines()[-1] == (
        "ci-local: 1 steps passed, 0 skipped (partial run)"
    )


def test_only_runs_selected_steps_and_marks_failure(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--only", "build,format")

    assert result.returncode == 1
    assert "==> summary (partial run: build,format)" in result.stdout
    assert result.stdout.index("==> mojo format") < result.stdout.index(
        "==> build -Werror"
    )
    assert "==> hygiene" not in result.stdout
    assert result.stdout.splitlines()[-1] == (
        "ci-local: 1 step(s) failed (partial run)"
    )


def test_only_gpu_tests_without_a_gpu_fails_as_no_selected_step_ran(
    fake_root: Path, tmp_path: Path
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia_smi = fake_bin / "nvidia-smi"
    nvidia_smi.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    nvidia_smi.chmod(0o755)

    result = run_ci_local(fake_root, "--only", "gpu-tests", extra_path=fake_bin)

    assert result.returncode == 1
    assert "==> summary (partial run: gpu-tests)" in result.stdout
    assert "PASS" not in result.stdout
    assert result.stderr == "ci-local: no selected step ran\n"
