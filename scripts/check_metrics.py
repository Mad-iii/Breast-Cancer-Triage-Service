"""Compare two metrics.json files number by number. Used in CI to confirm a retrain reproduces the committed results."""
import json
import math
import sys


def walk(a, b, path=""):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), f"keys differ at {path or '/'}"
        for k in a:
            yield from walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), f"length differs at {path}"
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, f"{path}[{i}]")
    else:
        yield path, a, b


def main(committed, fresh, tol=1e-6):
    bad = []
    for path, x, y in walk(json.load(open(committed)), json.load(open(fresh))):
        same = math.isclose(x, y, abs_tol=tol) if isinstance(x, float) else x == y
        if not same:
            bad.append((path, x, y))
    for path, x, y in bad:
        print(f"MISMATCH {path}: committed {x} != retrained {y}")
    print("metrics reproduce" if not bad else f"{len(bad)} metric(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
