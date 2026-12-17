"""Installation test: run ChromoScaf on examples/synthetic_spectra.csv and compare with examples/expected_output/.

Numeric cells may differ by at most 0.002 (torch/numpy versions can change the last digit); text cells are compared after removing
numbers. python self_test.py
"""
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOL = 0.002


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def main():
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, "-m", "chromoscaf", str(ROOT / "examples/synthetic_spectra.csv"), "--no-figure",
                            "--out", td], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
        if r.returncode:
            sys.exit("Run failed:\n" + r.stderr[-2000:])
        bad = []
        for name in ("chromoscaf_supergroups.csv", "chromoscaf_scaffold_profile.csv"):
            a, b = read(Path(td) / name), read(ROOT / "examples/expected_output" / name)
            if len(a) != len(b) or list(a[0]) != list(b[0]):
                bad.append(f"{name}: different rows or columns")
                continue
            for x, y in zip(a, b):
                for k in y:
                    u, v = num(x[k]), num(y[k])
                    if u is not None and v is not None:
                        if abs(u - v) > TOL:
                            bad.append(f"{name} {y['sample']} {k}: {x[k]} != {y[k]}")
                    elif re.sub(r"[\d.]+", "#", x[k]) != re.sub(r"[\d.]+", "#", y[k]):
                        bad.append(f"{name} {y['sample']} {k}: '{x[k]}' != '{y[k]}'")
    if bad:
        print("FAILED:\n  " + "\n  ".join(bad[:20]))
        sys.exit(1)
    print("PASSED: the result matches the expected output.")


if __name__ == "__main__":
    main()
