from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_pins(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, version = line.partition("==")
        assert sep == "==", f"{path.name}: unpinned requirement {line!r}"
        pins[name.lower().replace("_", "-")] = version
    return pins


def test_sub_requirements_are_strict_lockfile_subsets() -> None:
    lock = parse_pins(REPO_ROOT / "requirements.lock")
    subset_files = sorted(REPO_ROOT.glob("requirements-*.txt"))
    assert subset_files
    for subset_file in subset_files:
        pins = parse_pins(subset_file)
        assert pins
        for name, version in pins.items():
            assert name in lock, f"{subset_file.name}: {name} not in requirements.lock"
            assert lock[name] == version, (
                f"{subset_file.name}: {name}=={version} "
                f"but lockfile has {lock[name]}"
            )
