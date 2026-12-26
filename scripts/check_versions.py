from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path


def read_pyproject(path: Path) -> str:
    with path.open("rb") as file:
        version = tomllib.load(file)["project"]["version"]
    if not isinstance(version, str):
        raise ValueError("version must be a string")
    return version


def read_mojo(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    matches = re.findall(
        r'^comptime VERSION = "([^"]+)"$', text, re.MULTILINE
    )
    if len(matches) != 1:
        raise ValueError("expected exactly one comptime VERSION")
    return matches[0]


def read_lock(path: Path) -> str:
    with path.open("rb") as file:
        data = tomllib.load(file)
    packages = [
        package
        for package in data["package"]
        if package.get("name") == "mojo-dllm"
        and package.get("source") == {"virtual": "."}
    ]
    if len(packages) != 1:
        raise ValueError("expected exactly one virtual mojo-dllm package")
    version = packages[0]["version"]
    if not isinstance(version, str):
        raise ValueError("version must be a string")
    return version


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--tag")
    args = parser.parse_args()

    if args.tag is not None and not re.fullmatch(
        r"v[0-9]+\.[0-9]+\.[0-9]+", args.tag
    ):
        print(f"tag must look like vX.Y.Z: {args.tag}", file=sys.stderr)
        return 2

    versions = {}
    readers = (
        ("pyproject.toml", read_pyproject),
        ("src/main.mojo", read_mojo),
        ("uv.lock", read_lock),
    )

    for name, reader in readers:
        try:
            versions[name] = reader(args.root / name)
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"{name}: {error}", file=sys.stderr)
            return 1

    if len(set(versions.values())) != 1:
        print(
            "version mismatch: "
            f"pyproject.toml={versions['pyproject.toml']} "
            f"src/main.mojo={versions['src/main.mojo']} "
            f"uv.lock={versions['uv.lock']}"
        )
        return 1

    version = versions["pyproject.toml"]

    if args.tag is not None:
        if args.tag[1:] != version:
            print(
                f"tag {args.tag} does not match version {version}",
                file=sys.stderr,
            )
            return 1

        try:
            changelog = (args.root / "CHANGELOG.md").read_text(
                encoding="utf-8"
            )
        except OSError as error:
            print(f"CHANGELOG.md: {error}", file=sys.stderr)
            return 1

        if not re.search(
            rf"(?m)^## \[{re.escape(version)}\]", changelog
        ):
            print(
                f"CHANGELOG.md has no section for {version}",
                file=sys.stderr,
            )
            return 1

    print(f"versions agree: {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
