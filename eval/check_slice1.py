"""Check slice 1: compare Qasida test output against the NumPy expected file.

Usage: python3 eval/check_slice1.py [qasida_stdout_file]
  (reads stdin when no file is given)
Exits 0 when every output's max abs diff < 1e-4, else 1.
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-4


def parse_labeled(text):
    out = {}
    for line in text.strip().split("\n"):
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = np.array([float(v) for v in parts[1:]],
                                         dtype=np.float64)
            except ValueError:
                continue  # e.g. the elapsed_us = line; not a vector
    return out


def main():
    with open(os.path.join(HERE, "expected_slice1.txt")) as f:
        expected = parse_labeled(f.read())
    src = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
    got = parse_labeled(src)
    ok = True
    for label, want in expected.items():
        if label not in got:
            print(f"{label:12s} MISSING from Qasida output")
            ok = False
            continue
        g = got[label]
        if g.shape != want.shape:
            print(f"{label:12s} SHAPE {g.shape} != {want.shape}")
            ok = False
            continue
        diff = float(np.max(np.abs(g - want))) if want.size else 0.0
        status = "PASS" if diff < TOL else "FAIL"
        if diff >= TOL:
            ok = False
        print(f"{label:12s} max|diff| = {diff:.3e}  {status}")
    print("SLICE1 " + ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
