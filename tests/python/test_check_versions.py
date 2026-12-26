from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_versions.py"


def make_root(
    tmp_path: Path,
    versions: tuple[str, str, str] = ("1.2.3", "1.2.3", "1.2.3"),
    changelog: str = "",
) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nversion = "{versions[0]}"\n'
    )
    (tmp_path / "src/main.mojo").write_text(
        f'comptime VERSION = "{versions[1]}"\n'
    )
    (tmp_path / "uv.lock").write_text(
        '[[package]]\n'
        'name = "mojo-dllm"\n'
        f'version = "{versions[2]}"\n'
        'source = { virtual = "." }\n'
    )
    (tmp_path / "CHANGELOG.md").write_text(changelog)
    return tmp_path


def run_check(root: Path, tag: str | None = None) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(SCRIPT), "--root", str(root)]
    if tag is not None:
        command.extend(["--tag", tag])
    return subprocess.run(command, capture_output=True, text=True, check=False)


def test_versions_agree(tmp_path: Path) -> None:
    result = run_check(make_root(tmp_path))
    assert result.returncode == 0
    assert result.stdout.strip() == "versions agree: 1.2.3"


@pytest.mark.parametrize(
    "versions",
    [
        ("1.2.4", "1.2.3", "1.2.3"),
        ("1.2.3", "1.2.4", "1.2.3"),
        ("1.2.3", "1.2.3", "1.2.4"),
    ],
)
def test_version_mismatch(
    tmp_path: Path, versions: tuple[str, str, str]
) -> None:
    result = run_check(make_root(tmp_path, versions))
    expected = (
        f"version mismatch: pyproject.toml={versions[0]} "
        f"src/main.mojo={versions[1]} uv.lock={versions[2]}"
    )
    assert result.returncode == 1
    assert result.stdout.strip() == expected


def test_missing_mojo_version(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    (root / "src/main.mojo").write_text("fn main():\n")
    result = run_check(root)
    output = result.stdout + result.stderr
    assert result.returncode == 1
    assert "src/main.mojo" in output
    assert "agree" not in output


def test_matching_tag_and_changelog(tmp_path: Path) -> None:
    root = make_root(tmp_path, changelog="## [1.2.3] - 2026-01-01\n")
    result = run_check(root, "v1.2.3")
    assert result.returncode == 0
    assert "versions agree: 1.2.3" in result.stdout


def test_missing_changelog_section(tmp_path: Path) -> None:
    result = run_check(make_root(tmp_path), "v1.2.3")
    assert result.returncode == 1
    assert "CHANGELOG.md has no section for 1.2.3" in (
        result.stdout + result.stderr
    )


def test_tag_version_mismatch(tmp_path: Path) -> None:
    result = run_check(make_root(tmp_path), "v1.2.4")
    assert result.returncode == 1
    assert "v1.2.4" in (result.stdout + result.stderr)
    assert "1.2.3" in (result.stdout + result.stderr)


def test_invalid_tag(tmp_path: Path) -> None:
    result = run_check(make_root(tmp_path), "1.2.3")
    assert result.returncode == 2
    assert "tag must look like vX.Y.Z: 1.2.3" in (
        result.stdout + result.stderr
    )

def test_missing_project_section(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    (root / "pyproject.toml").write_text("")
    result = run_check(root)
    assert result.returncode == 1
    assert result.stderr.startswith("pyproject.toml:")
    assert "agree" not in result.stdout


def test_missing_lock_package(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    (root / "uv.lock").write_text("package = []\n")
    result = run_check(root)
    assert result.returncode == 1
    assert result.stderr.startswith("uv.lock:")
    assert "agree" not in result.stdout


def test_duplicate_mojo_version(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    (root / "src/main.mojo").write_text(
        'comptime VERSION = "1.2.3"\n'
        'comptime VERSION = "1.2.3"\n'
    )
    result = run_check(root)
    assert result.returncode == 1
    assert result.stderr.startswith("src/main.mojo:")
    assert "agree" not in result.stdout
