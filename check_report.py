"""Validate a full replay against the published machine-readable report."""
import json
import math
import sys
from pathlib import Path


def compare(a, b, path="report"):
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise ValueError(f"Keys differ at {path}")
        for key in a:
            compare(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            raise ValueError(f"Length differs at {path}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        if not isinstance(b, (int, float)) or not math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-8):
            raise ValueError(f"Estimate differs at {path}: {a} vs {b}")
    elif a != b:
        raise ValueError(f"Mismatch at {path}: {a} vs {b}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python check_report.py replay.json")
    base = Path(__file__).resolve().parent
    expected = json.loads((base / "expected/results.json").read_text(encoding="utf-8"))
    compare(expected, json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print("Full replay matches the archived estimates.")
